package ui

import (
	"context"
	"fmt"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWidgets/charts"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

var n1xThread20Labels = kit.Lits(
	"t0 (C1 X925)", "t1 (C1 X925)", "t2 (C1 X925)", "t3 (C1 X925)", "t4 (C1 X925)",
	"t5 (C0 X925)", "t6 (C0 X925)", "t7 (C0 X925)", "t8 (C0 X925)", "t9 (C0 X925)",
	"t10 (C1 A725)", "t11 (C1 A725)", "t12 (C1 A725)", "t13 (C1 A725)", "t14 (C1 A725)",
	"t15 (C0 A725)", "t16 (C0 A725)", "t17 (C0 A725)", "t18 (C0 A725)", "t19 (C0 A725)",
)

// All numbers below come directly from steady-state 20-core AArch64 PC sampling
// on NVIDIA RTX Spark N1X (Windows 11 ARM64, -j 20, 4-tier cluster pinning)
// symbolized against all 1,472 labels in src/aarch64/neon3d_n1x.hex.
var n1xFlameWorkloads = map[string]flameWorkload{
	"720p": {
		Key: "720p", Label: "720p Ultra · 362 FPS · 2.75 ms", Summary: "1280x720 --fx-ultra -j 20 · 93,720 steady-state 20-core AArch64 PC samples (8dd4859)",
		Total: 93720, FrameMS: 2.75, FPS: 362,
		Merged: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon (10x X925 + 10x A725 · 720p Ultra · 362 FPS · 2.75 ms)", Category: "root", Samples: 93720,
			Note: "Steady-state 20-core AArch64 PC profile (1280x720 --fx-ultra -j 20 · steady-state AArch64 PC samples across all 20 pinned threads (8dd4859)) across 4 pinned clusters: C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "720p_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 42322, Note: "64x64 L1d-resident TBDR tile shading on N1X: 6-pipe Cortex-X925 NEON/SVE2 LD1W/LD1B hardware gathers (3.02x), FRECPE/FRSQRTE+1-NR replacing 0.25/c FDIV/FSQRT, dual-light 6-wide lockstep, Same-Texel Single-Load 4x4 PCF fast path, and 8W FP16 ACES.",
					Children: []flameNode{
						{ID: "720p_p4_shade_0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 25501, Note: "Core 4-wide NEON SoA material evaluation using SVE2 PTRUE + LD1W/LD1B hardware gathers across all texture & mip sites (3.02x vs scalar UMOV+LDR+INS) and FRECPE/FRSQRTE+1-NR.",
							Children: []flameNode{
								{ID: "720p_p4_shade_0_l0", Name: "p4q_2k_pt", Category: "shading", Samples: 6147, Note: "Machine-code label `p4q_2k_pt` inside 4-Wide SoA PBR + SVE2 Gather (6.56% of total 20-core samples; 24.1% of kernel)."},
								{ID: "720p_p4_shade_0_l1", Name: "p4q_nobump", Category: "shading", Samples: 2873, Note: "Machine-code label `p4q_nobump` inside 4-Wide SoA PBR + SVE2 Gather (3.07% of total 20-core samples; 11.3% of kernel)."},
								{ID: "720p_p4_shade_0_l2", Name: "p4q_tx_mip", Category: "shading", Samples: 2688, Note: "Machine-code label `p4q_tx_mip` inside 4-Wide SoA PBR + SVE2 Gather (2.87% of total 20-core samples; 10.5% of kernel)."},
								{ID: "720p_p4_shade_0_l3", Name: "p4q_tx_done", Category: "shading", Samples: 859, Note: "Machine-code label `p4q_tx_done` inside 4-Wide SoA PBR + SVE2 Gather (0.92% of total 20-core samples; 3.4% of kernel)."},
								{ID: "720p_p4_shade_0_l4", Name: "p4q_ndotl_clamp", Category: "shading", Samples: 804, Note: "Machine-code label `p4q_ndotl_clamp` inside 4-Wide SoA PBR + SVE2 Gather (0.86% of total 20-core samples; 3.2% of kernel)."},
								{ID: "720p_p4_shade_0_other", Name: "other (65 labels)", Category: "shading", Samples: 12130, Note: "Remaining 65 smaller labels inside 4-Wide SoA PBR + SVE2 Gather."},
							},
						},
						{ID: "720p_p4_shade_1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 4599, Note: "Wave 5 dual-light 6-wide lockstep (w5 == 15) + 2.5D Z-band culled lighting loop filling all 6 X925 FP32 FMLA pipes simultaneously.",
							Children: []flameNode{
								{ID: "720p_p4_shade_1_l0", Name: "p4q_dl_gnext", Category: "shading", Samples: 1985, Note: "Machine-code label `p4q_dl_gnext` inside Tiled Lights (Dual-Light 6W) (2.12% of total 20-core samples; 43.2% of kernel)."},
								{ID: "720p_p4_shade_1_l1", Name: "p4q_dl_nospot", Category: "shading", Samples: 1668, Note: "Machine-code label `p4q_dl_nospot` inside Tiled Lights (Dual-Light 6W) (1.78% of total 20-core samples; 36.3% of kernel)."},
								{ID: "720p_p4_shade_1_l2", Name: "p4q_dl_grp", Category: "shading", Samples: 629, Note: "Machine-code label `p4q_dl_grp` inside Tiled Lights (Dual-Light 6W) (0.67% of total 20-core samples; 13.7% of kernel)."},
								{ID: "720p_p4_shade_1_other", Name: "other (5 labels)", Category: "shading", Samples: 317, Note: "Remaining 5 smaller labels inside Tiled Lights (Dual-Light 6W)."},
							},
						},
						{ID: "720p_p4_shade_2", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 4207, Note: "8-wide IEEE FP16 (.8H) ACES filmic tonemapping and sRGB pack exploiting X925's 6-pipe 48 FP16 FMA/c array.",
							Children: []flameNode{
								{ID: "720p_p4_shade_2_l0", Name: "p4q8_aces", Category: "shading", Samples: 3106, Note: "Machine-code label `p4q8_aces` inside 8W FP16 ACES + Pack (3.31% of total 20-core samples; 73.8% of kernel)."},
								{ID: "720p_p4_shade_2_l1", Name: "p4q_aces", Category: "shading", Samples: 1101, Note: "Machine-code label `p4q_aces` inside 8W FP16 ACES + Pack (1.17% of total 20-core samples; 26.2% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 3692, Note: "Wave 2 SVE2 LD1B direct SoA octahedral HDRI lookup eliminating 4-lane VTRN transpose overhead.",
							Children: []flameNode{
								{ID: "720p_p4_shade_3_l0", Name: "p4q_hdri", Category: "shading", Samples: 3692, Note: "Machine-code label `p4q_hdri` inside IBL / Octant HDRI (SVE2 SoA) (3.94% of total 20-core samples; 100.0% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 2952, Note: "Wave 4 Same-Texel Single-Load 4x4 PCF fast path (all-lit/all-shadowed box reject in 18 insns + Wave 8b single-FMOV check) slashing sample_shadow_pcf to <1.6%.",
							Children: []flameNode{
								{ID: "720p_p4_shade_4_l0", Name: "sample_shadow_pcf", Category: "shading", Samples: 1562, Note: "Machine-code label `sample_shadow_pcf` inside Shadows (Same-Texel + 4x4 PCF) (1.67% of total 20-core samples; 52.9% of kernel)."},
								{ID: "720p_p4_shade_4_l1", Name: "p4q_do_pcf", Category: "shading", Samples: 928, Note: "Machine-code label `p4q_do_pcf` inside Shadows (Same-Texel + 4x4 PCF) (0.99% of total 20-core samples; 31.4% of kernel)."},
								{ID: "720p_p4_shade_4_l2", Name: "p4q_shadow", Category: "shading", Samples: 462, Note: "Machine-code label `p4q_shadow` inside Shadows (Same-Texel + 4x4 PCF) (0.49% of total 20-core samples; 15.7% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 1174, Note: "16-slot direct-mapped L1d triangle plane-equation cache + Wave 5 p4q_tri8 fast entry and fast_rcp fill.",
							Children: []flameNode{
								{ID: "720p_p4_shade_5_l0", Name: "p4_oid_st", Category: "shading", Samples: 647, Note: "Machine-code label `p4_oid_st` inside 16-Slot L1d Tri-Cache + TBN (0.69% of total 20-core samples; 55.1% of kernel)."},
								{ID: "720p_p4_shade_5_l1", Name: "p4_tc_fill", Category: "shading", Samples: 376, Note: "Machine-code label `p4_tc_fill` inside 16-Slot L1d Tri-Cache + TBN (0.40% of total 20-core samples; 32.0% of kernel)."},
								{ID: "720p_p4_shade_5_l2", Name: "p4q_tc_ok", Category: "shading", Samples: 56, Note: "Machine-code label `p4q_tc_ok` inside 16-Slot L1d Tri-Cache + TBN (0.06% of total 20-core samples; 4.8% of kernel)."},
								{ID: "720p_p4_shade_5_other", Name: "other (5 labels)", Category: "shading", Samples: 95, Note: "Remaining 5 smaller labels inside 16-Slot L1d Tri-Cache + TBN."},
							},
						},
						{ID: "720p_p4_shade_6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 197, Note: "Wave 5 6-wide tree-reduced tile depth min/max scan (p4_zscan) feeding the 2.5D light bitmask.",
							Children: []flameNode{
								{ID: "720p_p4_shade_6_l0", Name: "p4_zscan", Category: "shading", Samples: 184, Note: "Machine-code label `p4_zscan` inside 2.5D Tile Z-Cull (0.20% of total 20-core samples; 93.4% of kernel)."},
								{ID: "720p_p4_shade_6_l1", Name: "p4_zcull_lp", Category: "shading", Samples: 13, Note: "Machine-code label `p4_zcull_lp` inside 2.5D Tile Z-Cull (0.01% of total 20-core samples; 6.6% of kernel)."},
							},
						},
					},
				},
				{ID: "720p_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 34454, Note: "4-Mode Heterogeneous DSU Dispatcher & batched ST_ITEMS_DONE barrier: intentionally parks 10x A725 cores during small <=128-tile passes at 720p (avoiding 220.1 ns C0<->C1 bounces), then lights up all 20 cores at 4K (cutting sync 2.62x to 14.09%).",
					Children: []flameNode{
						{ID: "720p_sync_bar_0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 32252, Note: "Wait-loop spin (wl_spin), batched ST_ITEMS_DONE (1 LDADDAL/thread/phase), and 4-mode heterogeneous DSU work-claiming.",
							Children: []flameNode{
								{ID: "720p_sync_bar_0_l0", Name: "wl_spin", Category: "sync", Samples: 31471, Note: "Machine-code label `wl_spin` inside Ticket Barrier & DSU Dispatch (33.58% of total 20-core samples; 97.6% of kernel)."},
								{ID: "720p_sync_bar_0_l1", Name: "dp_wait", Category: "sync", Samples: 409, Note: "Machine-code label `dp_wait` inside Ticket Barrier & DSU Dispatch (0.44% of total 20-core samples; 1.3% of kernel)."},
								{ID: "720p_sync_bar_0_l2", Name: "cwi_do_cas", Category: "sync", Samples: 211, Note: "Machine-code label `cwi_do_cas` inside Ticket Barrier & DSU Dispatch (0.23% of total 20-core samples; 0.7% of kernel)."},
								{ID: "720p_sync_bar_0_l3", Name: "cwi_retry", Category: "sync", Samples: 119, Note: "Machine-code label `cwi_retry` inside Ticket Barrier & DSU Dispatch (0.13% of total 20-core samples; 0.4% of kernel)."},
								{ID: "720p_sync_bar_0_l4", Name: "flush_items_done", Category: "sync", Samples: 9, Note: "Machine-code label `flush_items_done` inside Ticket Barrier & DSU Dispatch (0.01% of total 20-core samples; 0.0% of kernel)."},
								{ID: "720p_sync_bar_0_other", Name: "other (12 labels)", Category: "sync", Samples: 33, Note: "Remaining 12 smaller labels inside Ticket Barrier & DSU Dispatch."},
							},
						},
						{ID: "720p_sync_bar_1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 2202, Note: "Windows 11 ARM64 WaitOnAddress / WakeByAddressAll kernel sleep when A725 cores park during X925-only phases.",
							Children: []flameNode{
								{ID: "720p_sync_bar_1_l0", Name: "<win32_kernel_or_host>", Category: "sync", Samples: 2202, Note: "Machine-code label `<win32_kernel_or_host>` inside Win32 Futex / Syscall (2.35% of total 20-core samples; 100.0% of kernel)."},
							},
						},
					},
				},
				{ID: "720p_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10607, Note: "Super-fused post-FX stack: Bloom Stage 0 fused into Phase 5 (with whole-tile v15 dark-skip DC ZVA at 210.5 GB/s) + moving tiles of Phase 6, paired-Q GTAO, 4-texel vectorized Kawase upsample, and hoisted P7 Grade/CAS/AESE grain.",
					Children: []flameNode{
						{ID: "720p_p5_post_0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5813, Note: "Final display pass with Wave 6 hoisted row pointers, 0xFF unoccluded GTAO fast skip, 4-load CAS, AESE+AESMC grain (38.6x vs Wang), and STNP Q stores.",
							Children: []flameNode{
								{ID: "720p_p5_post_0_l0", Name: "p7_grain_done", Category: "postfx", Samples: 2711, Note: "Machine-code label `p7_grain_done` inside P7 Grade + CAS + Grain (2.89% of total 20-core samples; 46.6% of kernel)."},
								{ID: "720p_p5_post_0_l1", Name: "p7_bloom_done", Category: "postfx", Samples: 1994, Note: "Machine-code label `p7_bloom_done` inside P7 Grade + CAS + Grain (2.13% of total 20-core samples; 34.3% of kernel)."},
								{ID: "720p_p5_post_0_l2", Name: "p7_ca_done", Category: "postfx", Samples: 659, Note: "Machine-code label `p7_ca_done` inside P7 Grade + CAS + Grain (0.70% of total 20-core samples; 11.3% of kernel)."},
								{ID: "720p_p5_post_0_l3", Name: "p7_gtao_done", Category: "postfx", Samples: 112, Note: "Machine-code label `p7_gtao_done` inside P7 Grade + CAS + Grain (0.12% of total 20-core samples; 1.9% of kernel)."},
								{ID: "720p_p5_post_0_l4", Name: "p7_cas_done", Category: "postfx", Samples: 99, Note: "Machine-code label `p7_cas_done` inside P7 Grade + CAS + Grain (0.11% of total 20-core samples; 1.7% of kernel)."},
								{ID: "720p_p5_post_0_other", Name: "other (12 labels)", Category: "postfx", Samples: 238, Note: "Remaining 12 smaller labels inside P7 Grade + CAS + Grain."},
							},
						},
						{ID: "720p_p5_post_1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 2154, Note: "Bit-exact 3-insn UHADD/URHADD TAA resolve super-fused with Bloom Stage 0 + whole-tile v15 dark-skip DC ZVA clear (210.5 GB/s).",
							Children: []flameNode{
								{ID: "720p_p5_post_1_l0", Name: "p5s_x", Category: "postfx", Samples: 1152, Note: "Machine-code label `p5s_x` inside P5 TAA + Fused Bloom0 (DC ZVA) (1.23% of total 20-core samples; 53.5% of kernel)."},
								{ID: "720p_p5_post_1_l1", Name: "p5_q_move", Category: "postfx", Samples: 283, Note: "Machine-code label `p5_q_move` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.30% of total 20-core samples; 13.1% of kernel)."},
								{ID: "720p_p5_post_1_l2", Name: "p5s_blend", Category: "postfx", Samples: 280, Note: "Machine-code label `p5s_blend` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.30% of total 20-core samples; 13.0% of kernel)."},
								{ID: "720p_p5_post_1_other", Name: "other (19 labels)", Category: "postfx", Samples: 439, Note: "Remaining 19 smaller labels inside P5 TAA + Fused Bloom0 (DC ZVA)."},
							},
						},
						{ID: "720p_p5_post_2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1115, Note: "Wave 3 paired LDP Q horizon-based AO with 4-tile (128 B) cache-isolated cluster interleave eliminating OFF_GTAO_HALF false sharing.",
							Children: []flameNode{
								{ID: "720p_p5_post_2_l0", Name: "p9_tap", Category: "postfx", Samples: 1020, Note: "Machine-code label `p9_tap` inside P9 Tiled GTAO (1.09% of total 20-core samples; 91.5% of kernel)."},
								{ID: "720p_p5_post_2_l1", Name: "p9_x", Category: "postfx", Samples: 56, Note: "Machine-code label `p9_x` inside P9 Tiled GTAO (0.06% of total 20-core samples; 5.0% of kernel)."},
								{ID: "720p_p5_post_2_l2", Name: "p9_skip8", Category: "postfx", Samples: 35, Note: "Machine-code label `p9_skip8` inside P9 Tiled GTAO (0.04% of total 20-core samples; 3.1% of kernel)."},
								{ID: "720p_p5_post_2_other", Name: "other (3 labels)", Category: "postfx", Samples: 4, Note: "Remaining 3 smaller labels inside P9 Tiled GTAO."},
							},
						},
						{ID: "720p_p5_post_3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 913, Note: "Wave 5 4-output-texel vectorized Kawase upsample with zero-write skip (-30% 4K P10_b4) & RGBA16F downsample.",
							Children: []flameNode{
								{ID: "720p_p5_post_3_l0", Name: "p10_dn_x", Category: "postfx", Samples: 446, Note: "Machine-code label `p10_dn_x` inside P10 Kawase Bloom (0.48% of total 20-core samples; 48.8% of kernel)."},
								{ID: "720p_p5_post_3_l1", Name: "p10_up_x", Category: "postfx", Samples: 301, Note: "Machine-code label `p10_up_x` inside P10 Kawase Bloom (0.32% of total 20-core samples; 33.0% of kernel)."},
								{ID: "720p_p5_post_3_l2", Name: "p10_dn_1", Category: "postfx", Samples: 66, Note: "Machine-code label `p10_dn_1` inside P10 Kawase Bloom (0.07% of total 20-core samples; 7.2% of kernel)."},
								{ID: "720p_p5_post_3_other", Name: "other (10 labels)", Category: "postfx", Samples: 100, Note: "Remaining 10 smaller labels inside P10 Kawase Bloom."},
							},
						},
						{ID: "720p_p5_post_4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 612, Note: "180-deg velocity-guided motion blur super-fused with bloom0_one_tile for moving tiles so separate P10 Stage-0 barrier is eliminated.",
							Children: []flameNode{
								{ID: "720p_p5_post_4_l0", Name: "p6_x", Category: "postfx", Samples: 125, Note: "Machine-code label `p6_x` inside P6 Motion Blur + Fused Bloom0 (0.13% of total 20-core samples; 20.4% of kernel)."},
								{ID: "720p_p5_post_4_l1", Name: "p6_q_nz", Category: "postfx", Samples: 99, Note: "Machine-code label `p6_q_nz` inside P6 Motion Blur + Fused Bloom0 (0.11% of total 20-core samples; 16.2% of kernel)."},
								{ID: "720p_p5_post_4_l2", Name: "p6_q_div9", Category: "postfx", Samples: 57, Note: "Machine-code label `p6_q_div9` inside P6 Motion Blur + Fused Bloom0 (0.06% of total 20-core samples; 9.3% of kernel)."},
								{ID: "720p_p5_post_4_other", Name: "other (34 labels)", Category: "postfx", Samples: 331, Note: "Remaining 34 smaller labels inside P6 Motion Blur + Fused Bloom0."},
							},
						},
					},
				},
				{ID: "720p_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 4158, Note: "8-pixel (2x4) paired LDP/STP Q V-Buffer triangle rasterizer (p4_vx8) halving inner-loop branches and saturating X925's 4x 128-bit L1 load/store pipes.",
					Children: []flameNode{
						{ID: "720p_p4_rast_0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 4158, Note: "Wave 2 8-pixel paired LDP/STP Q V-Buffer rasterizer (p4_vx8) + fast L1d tile clear.",
							Children: []flameNode{
								{ID: "720p_p4_rast_0_l0", Name: "p4_vx8", Category: "raster", Samples: 3557, Note: "Machine-code label `p4_vx8` inside V-Buffer 2x4 Paired-Q Raster (3.80% of total 20-core samples; 85.5% of kernel)."},
								{ID: "720p_p4_rast_0_l1", Name: "p4_vx", Category: "raster", Samples: 484, Note: "Machine-code label `p4_vx` inside V-Buffer 2x4 Paired-Q Raster (0.52% of total 20-core samples; 11.6% of kernel)."},
								{ID: "720p_p4_rast_0_l2", Name: "p4_clr_l1", Category: "raster", Samples: 115, Note: "Machine-code label `p4_clr_l1` inside V-Buffer 2x4 Paired-Q Raster (0.12% of total 20-core samples; 2.8% of kernel)."},
								{ID: "720p_p4_rast_0_other", Name: "other (1 labels)", Category: "raster", Samples: 2, Note: "Remaining 1 smaller labels inside V-Buffer 2x4 Paired-Q Raster."},
							},
						},
					},
				},
				{ID: "720p_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 2179, Note: "Pinned exclusively to Cluster 1's 5x Cortex-X925 (16 MiB L3) so vertex transform, skeletal skinning, 64x64 tile binning, and 64-band shadow raster never pay the 220.1 ns C0<->C1 fabric hop.",
					Children: []flameNode{
						{ID: "720p_p13_geom_0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1090, Note: "5-core C1 X925 (16 MiB L3) 64x64 tile binning with zero cross-cluster atomic contention.",
							Children: []flameNode{
								{ID: "720p_p13_geom_0_l0", Name: "p2_sh_vtx", Category: "geom", Samples: 151, Note: "Machine-code label `p2_sh_vtx` inside P2 64x64 Tile Binning (0.16% of total 20-core samples; 13.9% of kernel)."},
								{ID: "720p_p13_geom_0_l1", Name: "p2_cam_setup", Category: "geom", Samples: 149, Note: "Machine-code label `p2_cam_setup` inside P2 64x64 Tile Binning (0.16% of total 20-core samples; 13.7% of kernel)."},
								{ID: "720p_p13_geom_0_l2", Name: "p2_lp", Category: "geom", Samples: 134, Note: "Machine-code label `p2_lp` inside P2 64x64 Tile Binning (0.14% of total 20-core samples; 12.3% of kernel)."},
								{ID: "720p_p13_geom_0_other", Name: "other (32 labels)", Category: "geom", Samples: 656, Note: "Remaining 32 smaller labels inside P2 64x64 Tile Binning."},
							},
						},
						{ID: "720p_p13_geom_1", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 584, Note: "5-core C1 X925 (16 MiB L3) 64-band shadow depth rasterization.",
							Children: []flameNode{
								{ID: "720p_p13_geom_1_l0", Name: "p3_cb_lp", Category: "geom", Samples: 338, Note: "Machine-code label `p3_cb_lp` inside P3 64-Band Shadow Map (0.36% of total 20-core samples; 57.9% of kernel)."},
								{ID: "720p_p13_geom_1_l1", Name: "p3_tri", Category: "geom", Samples: 128, Note: "Machine-code label `p3_tri` inside P3 64-Band Shadow Map (0.14% of total 20-core samples; 21.9% of kernel)."},
								{ID: "720p_p13_geom_1_l2", Name: "p3_rx", Category: "geom", Samples: 115, Note: "Machine-code label `p3_rx` inside P3 64-Band Shadow Map (0.12% of total 20-core samples; 19.7% of kernel)."},
								{ID: "720p_p13_geom_1_other", Name: "other (2 labels)", Category: "geom", Samples: 3, Note: "Remaining 2 smaller labels inside P3 64-Band Shadow Map."},
							},
						},
						{ID: "720p_p13_geom_2", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 490, Note: "5-core C1 X925 (16 MiB L3) vertex transform, fused 4-wide NEON skeletal skinning, and 3D near-plane clipping.",
							Children: []flameNode{
								{ID: "720p_p13_geom_2_l0", Name: "p1_fps_vtx", Category: "geom", Samples: 119, Note: "Machine-code label `p1_fps_vtx` inside P1 Vertex + Skin + Clip (0.13% of total 20-core samples; 24.3% of kernel)."},
								{ID: "720p_p13_geom_2_l1", Name: "skf_norm", Category: "geom", Samples: 89, Note: "Machine-code label `skf_norm` inside P1 Vertex + Skin + Clip (0.09% of total 20-core samples; 18.2% of kernel)."},
								{ID: "720p_p13_geom_2_l2", Name: "skin_vtx_fused", Category: "geom", Samples: 45, Note: "Machine-code label `skin_vtx_fused` inside P1 Vertex + Skin + Clip (0.05% of total 20-core samples; 9.2% of kernel)."},
								{ID: "720p_p13_geom_2_other", Name: "other (20 labels)", Category: "geom", Samples: 237, Note: "Remaining 20 smaller labels inside P1 Vertex + Skin + Clip."},
							},
						},
						{ID: "720p_p13_geom_3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 15, Note: "Per-frame setup, Jolt NEON rigid-body physics, 24-register Lua JIT, and HUD overlay (<0.01% of total silicon time).",
							Children: []flameNode{
								{ID: "720p_p13_geom_3_l0", Name: "run_phase_work", Category: "geom", Samples: 5, Note: "Machine-code label `run_phase_work` inside P0 Setup / Physics / HUD (0.01% of total 20-core samples; 33.3% of kernel)."},
								{ID: "720p_p13_geom_3_l1", Name: "ecs_cull_frustum", Category: "geom", Samples: 2, Note: "Machine-code label `ecs_cull_frustum` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 13.3% of kernel)."},
								{ID: "720p_p13_geom_3_l2", Name: "wl_wake", Category: "geom", Samples: 2, Note: "Machine-code label `wl_wake` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 13.3% of kernel)."},
								{ID: "720p_p13_geom_3_other", Name: "other (6 labels)", Category: "geom", Samples: 6, Note: "Remaining 6 smaller labels inside P0 Setup / Physics / HUD."},
							},
						},
					},
				},
			},
		},
		ByCluster: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon by DSU Cluster (720p Ultra · 362 FPS · 2.75 ms)", Category: "root", Samples: 93720,
			Note: "Cluster-sharded breakdown exposing our 4-Mode Heterogeneous DSU Scheduler across C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "720p_c1_x925", Name: "Cluster 1 · 5× Cortex-X925 (16 MiB L3)", Category: "cluster1", Samples: 23430, Note: "Primary 5-core Cortex-X925 cluster (16 MiB L3): handles 100% of 5-core P1–P3 geometry/binning/shadow, 10-core Post-FX at 720p, and all-20-core P4 TBDR shading & 4K Post-FX.",
					Children: []flameNode{
						{ID: "720p_c1_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 10872, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Shading (TBDR): 46.4% of cluster time (11.60% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 6429, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 27.4% of this cluster's time (6.86% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1707, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 8W FP16 ACES + Pack: 7.3% of this cluster's time (1.82% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1179, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.0% of this cluster's time (1.26% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 624, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 2.7% of this cluster's time (0.67% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 600, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 2.6% of this cluster's time (0.64% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 295, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.3% of this cluster's time (0.31% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 38, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.04% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 5785, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P5–P10 · Post-FX: 24.7% of cluster time (6.17% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 2946, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P7 Grade + CAS + Grain: 12.6% of this cluster's time (3.14% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 1042, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 4.4% of this cluster's time (1.11% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k2", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 891, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P10 Kawase Bloom: 3.8% of this cluster's time (0.95% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k3", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 597, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P9 Tiled GTAO: 2.5% of this cluster's time (0.64% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 309, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.3% of this cluster's time (0.33% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 3614, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> Sync / Barrier & Idle: 15.4% of cluster time (3.86% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 2936, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 12.5% of this cluster's time (3.13% of 20-core total)."},
								{ID: "720p_c1_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 678, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Win32 Futex / Syscall: 2.9% of this cluster's time (0.72% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 2165, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P1–P3 · Geom & Shadow: 9.2% of cluster time (2.31% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1088, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P2 64x64 Tile Binning: 4.6% of this cluster's time (1.16% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k1", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 582, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P3 64-Band Shadow Map: 2.5% of this cluster's time (0.62% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k2", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 486, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P1 Vertex + Skin + Clip: 2.1% of this cluster's time (0.52% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 9, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.01% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 994, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Raster (V-Buffer): 4.2% of cluster time (1.06% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 994, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.2% of this cluster's time (1.06% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c0_x925", Name: "Cluster 0 · 5× Cortex-X925 (8 MiB L3)", Category: "cluster2", Samples: 23430, Note: "Secondary 5-core Cortex-X925 cluster (8 MiB L3): joins P4 TBDR shading and 10-core Post-FX, skipping C1-local P1–P3 to avoid 220.1 ns cross-cluster L3 bounces.",
					Children: []flameNode{
						{ID: "720p_c0_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 11040, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Shading (TBDR): 47.1% of cluster time (11.78% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 6670, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 28.5% of this cluster's time (7.12% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1574, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 8W FP16 ACES + Pack: 6.7% of this cluster's time (1.68% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1077, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 4.6% of this cluster's time (1.15% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k3", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 677, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 2.9% of this cluster's time (0.72% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k4", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 652, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 2.8% of this cluster's time (0.70% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 362, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.5% of this cluster's time (0.39% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 28, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 2.5D Tile Z-Cull: 0.1% of this cluster's time (0.03% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 6678, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> Sync / Barrier & Idle: 28.5% of cluster time (7.13% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 5901, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 25.2% of this cluster's time (6.30% of 20-core total)."},
								{ID: "720p_c0_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 777, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Win32 Futex / Syscall: 3.3% of this cluster's time (0.83% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 4808, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P5–P10 · Post-FX: 20.5% of cluster time (5.13% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 2865, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P7 Grade + CAS + Grain: 12.2% of this cluster's time (3.06% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 1112, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 4.7% of this cluster's time (1.19% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 518, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P9 Tiled GTAO: 2.2% of this cluster's time (0.55% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k3", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 302, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.3% of this cluster's time (0.32% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k4", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 11, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.01% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 898, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Raster (V-Buffer): 3.8% of cluster time (0.96% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 898, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 3.8% of this cluster's time (0.96% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 6, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.01% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p13_geom_k0", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 3, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_x925_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_x925_p13_geom_k2", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c1_a725", Name: "Cluster 1 · 5× Cortex-A725 (16 MiB L3)", Category: "cluster0", Samples: 23430, Note: "Efficiency 5-core Cortex-A725 cluster sharing C1's 16 MiB L3: joins heavy P4 TBDR shading (and 4K Post-FX), yields small <=128-tile passes to X925, and bows out on the last 8 items via Anti-A725-Tail Guard.",
					Children: []flameNode{
						{ID: "720p_c1_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 12397, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> Sync / Barrier & Idle: 52.9% of cluster time (13.23% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 11900, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 50.8% of this cluster's time (12.70% of 20-core total)."},
								{ID: "720p_c1_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 497, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Win32 Futex / Syscall: 2.1% of this cluster's time (0.53% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 9846, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Shading (TBDR): 42.0% of cluster time (10.51% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 6066, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 25.9% of this cluster's time (6.47% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 1688, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 7.2% of this cluster's time (1.80% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k2", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 776, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.3% of this cluster's time (0.83% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 614, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 2.6% of this cluster's time (0.66% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k4", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 453, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 8W FP16 ACES + Pack: 1.9% of this cluster's time (0.48% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 191, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.8% of this cluster's time (0.20% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 58, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.06% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1174, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Raster (V-Buffer): 5.0% of cluster time (1.25% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1174, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 5.0% of this cluster's time (1.25% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P5–P10 · Post-FX: 0.0% of cluster time (0.01% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p5_post_k0", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 8, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.01% of 20-core total)."},
								{ID: "720p_c1_a725_p5_post_k1", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P6 Motion Blur + Fused Bloom0: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c1_a725_p5_post_k2", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P7 Grade + CAS + Grain: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 3, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p13_geom_k0", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 2, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c1_a725_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c0_a725", Name: "Cluster 0 · 5× Cortex-A725 (8 MiB L3)", Category: "cluster0", Samples: 23430, Note: "Efficiency 5-core Cortex-A725 cluster sharing C0's 8 MiB L3: joins all-20-core P4 TBDR shading & 4K Post-FX with 4-tile (128 B) cache-isolated interleave eliminating OFF_GTAO_HALF false sharing.",
					Children: []flameNode{
						{ID: "720p_c0_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 11765, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> Sync / Barrier & Idle: 50.2% of cluster time (12.55% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 11515, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 49.1% of this cluster's time (12.29% of 20-core total)."},
								{ID: "720p_c0_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 250, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Win32 Futex / Syscall: 1.1% of this cluster's time (0.27% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 10564, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Shading (TBDR): 45.1% of cluster time (11.27% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 6336, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 27.0% of this cluster's time (6.76% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 1635, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 7.0% of this cluster's time (1.74% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k2", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 899, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.8% of this cluster's time (0.96% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 822, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.5% of this cluster's time (0.88% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k4", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 473, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 8W FP16 ACES + Pack: 2.0% of this cluster's time (0.50% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 326, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.4% of this cluster's time (0.35% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 73, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 2.5D Tile Z-Cull: 0.3% of this cluster's time (0.08% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1092, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Raster (V-Buffer): 4.7% of cluster time (1.17% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1092, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.7% of this cluster's time (1.17% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 5, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.01% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p13_geom_k0", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P3 64-Band Shadow Map: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p13_geom_k2", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p13_geom_k3", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 4, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P5–P10 · Post-FX: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p5_post_k0", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 3, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p5_post_k1", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P7 Grade + CAS + Grain: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
			},
		},
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 2, Values: []float64{2.29, 2.29, 2.34, 2.35, 2.33, 2.34, 2.35, 2.35, 2.35, 2.40, 2.08, 2.09, 2.08, 2.11, 2.14, 2.28, 2.23, 2.26, 2.25, 2.25}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 4, Values: []float64{1.28, 1.11, 1.23, 1.27, 1.28, 1.05, 1.03, 1.01, 1.02, 1.01, 0.00, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 7, Values: []float64{0.24, 0.22, 0.19, 0.19, 0.22, 0.18, 0.20, 0.19, 0.20, 0.18, 0.27, 0.26, 0.26, 0.24, 0.23, 0.22, 0.25, 0.22, 0.23, 0.25}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 3, Values: []float64{0.49, 0.45, 0.44, 0.47, 0.45, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "sync", Name: kit.Lit("Sync / Barrier & Idle"), Slot: 8, Values: []float64{0.70, 0.93, 0.80, 0.71, 0.71, 1.43, 1.41, 1.44, 1.42, 1.41, 2.65, 2.65, 2.65, 2.65, 2.63, 2.51, 2.51, 2.52, 2.52, 2.50}},
		},
	},
	"4k": {
		Key: "4k", Label: "4K UHD Ultra · 62 FPS · 16.06 ms", Summary: "3840x2160 --fx-ultra -j 20 · 194,800 steady-state 20-core AArch64 PC samples (8dd4859)",
		Total: 194800, FrameMS: 16.06, FPS: 62,
		Merged: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon (10x X925 + 10x A725 · 4K UHD Ultra · 62 FPS · 16.06 ms)", Category: "root", Samples: 194800,
			Note: "Steady-state 20-core AArch64 PC profile (3840x2160 --fx-ultra -j 20 · steady-state AArch64 PC samples across all 20 pinned threads (8dd4859)) across 4 pinned clusters: C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "4k_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 104814, Note: "64x64 L1d-resident TBDR tile shading on N1X: 6-pipe Cortex-X925 NEON/SVE2 LD1W/LD1B hardware gathers (3.02x), FRECPE/FRSQRTE+1-NR replacing 0.25/c FDIV/FSQRT, dual-light 6-wide lockstep, Same-Texel Single-Load 4x4 PCF fast path, and 8W FP16 ACES.",
					Children: []flameNode{
						{ID: "4k_p4_shade_0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 59238, Note: "Core 4-wide NEON SoA material evaluation using SVE2 PTRUE + LD1W/LD1B hardware gathers across all texture & mip sites (3.02x vs scalar UMOV+LDR+INS) and FRECPE/FRSQRTE+1-NR.",
							Children: []flameNode{
								{ID: "4k_p4_shade_0_l0", Name: "p4q_2k_pt", Category: "shading", Samples: 10677, Note: "Machine-code label `p4q_2k_pt` inside 4-Wide SoA PBR + SVE2 Gather (5.48% of total 20-core samples; 18.0% of kernel)."},
								{ID: "4k_p4_shade_0_l1", Name: "p4q_nobump", Category: "shading", Samples: 8793, Note: "Machine-code label `p4q_nobump` inside 4-Wide SoA PBR + SVE2 Gather (4.51% of total 20-core samples; 14.8% of kernel)."},
								{ID: "4k_p4_shade_0_l2", Name: "p4q_ndotl_clamp", Category: "shading", Samples: 2710, Note: "Machine-code label `p4q_ndotl_clamp` inside 4-Wide SoA PBR + SVE2 Gather (1.39% of total 20-core samples; 4.6% of kernel)."},
								{ID: "4k_p4_shade_0_l3", Name: "p4q_tx_done", Category: "shading", Samples: 2628, Note: "Machine-code label `p4q_tx_done` inside 4-Wide SoA PBR + SVE2 Gather (1.35% of total 20-core samples; 4.4% of kernel)."},
								{ID: "4k_p4_shade_0_l4", Name: "p4q_ndotl_fps", Category: "shading", Samples: 2281, Note: "Machine-code label `p4q_ndotl_fps` inside 4-Wide SoA PBR + SVE2 Gather (1.17% of total 20-core samples; 3.9% of kernel)."},
								{ID: "4k_p4_shade_0_other", Name: "other (66 labels)", Category: "shading", Samples: 32149, Note: "Remaining 66 smaller labels inside 4-Wide SoA PBR + SVE2 Gather."},
							},
						},
						{ID: "4k_p4_shade_1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 14164, Note: "8-wide IEEE FP16 (.8H) ACES filmic tonemapping and sRGB pack exploiting X925's 6-pipe 48 FP16 FMA/c array.",
							Children: []flameNode{
								{ID: "4k_p4_shade_1_l0", Name: "p4q8_aces", Category: "shading", Samples: 11470, Note: "Machine-code label `p4q8_aces` inside 8W FP16 ACES + Pack (5.89% of total 20-core samples; 81.0% of kernel)."},
								{ID: "4k_p4_shade_1_l1", Name: "p4q_aces", Category: "shading", Samples: 2600, Note: "Machine-code label `p4q_aces` inside 8W FP16 ACES + Pack (1.33% of total 20-core samples; 18.4% of kernel)."},
								{ID: "4k_p4_shade_1_l2", Name: "aces_srgb_pack_neon", Category: "shading", Samples: 94, Note: "Machine-code label `aces_srgb_pack_neon` inside 8W FP16 ACES + Pack (0.05% of total 20-core samples; 0.7% of kernel)."},
							},
						},
						{ID: "4k_p4_shade_2", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 13499, Note: "Wave 5 dual-light 6-wide lockstep (w5 == 15) + 2.5D Z-band culled lighting loop filling all 6 X925 FP32 FMLA pipes simultaneously.",
							Children: []flameNode{
								{ID: "4k_p4_shade_2_l0", Name: "p4q_dl_gnext", Category: "shading", Samples: 5888, Note: "Machine-code label `p4q_dl_gnext` inside Tiled Lights (Dual-Light 6W) (3.02% of total 20-core samples; 43.6% of kernel)."},
								{ID: "4k_p4_shade_2_l1", Name: "p4q_dl_nospot", Category: "shading", Samples: 4651, Note: "Machine-code label `p4q_dl_nospot` inside Tiled Lights (Dual-Light 6W) (2.39% of total 20-core samples; 34.5% of kernel)."},
								{ID: "4k_p4_shade_2_l2", Name: "p4q_dl_grp", Category: "shading", Samples: 1958, Note: "Machine-code label `p4q_dl_grp` inside Tiled Lights (Dual-Light 6W) (1.01% of total 20-core samples; 14.5% of kernel)."},
								{ID: "4k_p4_shade_2_l3", Name: "p4q_lights", Category: "shading", Samples: 728, Note: "Machine-code label `p4q_lights` inside Tiled Lights (Dual-Light 6W) (0.37% of total 20-core samples; 5.4% of kernel)."},
								{ID: "4k_p4_shade_2_l4", Name: "p4q_dl_l1", Category: "shading", Samples: 113, Note: "Machine-code label `p4q_dl_l1` inside Tiled Lights (Dual-Light 6W) (0.06% of total 20-core samples; 0.8% of kernel)."},
								{ID: "4k_p4_shade_2_other", Name: "other (3 labels)", Category: "shading", Samples: 161, Note: "Remaining 3 smaller labels inside Tiled Lights (Dual-Light 6W)."},
							},
						},
						{ID: "4k_p4_shade_3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 8611, Note: "Wave 2 SVE2 LD1B direct SoA octahedral HDRI lookup eliminating 4-lane VTRN transpose overhead.",
							Children: []flameNode{
								{ID: "4k_p4_shade_3_l0", Name: "p4q_hdri", Category: "shading", Samples: 8558, Note: "Machine-code label `p4q_hdri` inside IBL / Octant HDRI (SVE2 SoA) (4.39% of total 20-core samples; 99.4% of kernel)."},
								{ID: "4k_p4_shade_3_l1", Name: "bg_x", Category: "shading", Samples: 36, Note: "Machine-code label `bg_x` inside IBL / Octant HDRI (SVE2 SoA) (0.02% of total 20-core samples; 0.4% of kernel)."},
								{ID: "4k_p4_shade_3_l2", Name: "eh_fps_strips", Category: "shading", Samples: 13, Note: "Machine-code label `eh_fps_strips` inside IBL / Octant HDRI (SVE2 SoA) (0.01% of total 20-core samples; 0.2% of kernel)."},
								{ID: "4k_p4_shade_3_other", Name: "other (1 labels)", Category: "shading", Samples: 4, Note: "Remaining 1 smaller labels inside IBL / Octant HDRI (SVE2 SoA)."},
							},
						},
						{ID: "4k_p4_shade_4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 7388, Note: "Wave 4 Same-Texel Single-Load 4x4 PCF fast path (all-lit/all-shadowed box reject in 18 insns + Wave 8b single-FMOV check) slashing sample_shadow_pcf to <1.6%.",
							Children: []flameNode{
								{ID: "4k_p4_shade_4_l0", Name: "p4q_do_pcf", Category: "shading", Samples: 3240, Note: "Machine-code label `p4q_do_pcf` inside Shadows (Same-Texel + 4x4 PCF) (1.66% of total 20-core samples; 43.9% of kernel)."},
								{ID: "4k_p4_shade_4_l1", Name: "p4q_shadow", Category: "shading", Samples: 2137, Note: "Machine-code label `p4q_shadow` inside Shadows (Same-Texel + 4x4 PCF) (1.10% of total 20-core samples; 28.9% of kernel)."},
								{ID: "4k_p4_shade_4_l2", Name: "sample_shadow_pcf", Category: "shading", Samples: 2011, Note: "Machine-code label `sample_shadow_pcf` inside Shadows (Same-Texel + 4x4 PCF) (1.03% of total 20-core samples; 27.2% of kernel)."},
							},
						},
						{ID: "4k_p4_shade_5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 1402, Note: "16-slot direct-mapped L1d triangle plane-equation cache + Wave 5 p4q_tri8 fast entry and fast_rcp fill.",
							Children: []flameNode{
								{ID: "4k_p4_shade_5_l0", Name: "p4_oid_st", Category: "shading", Samples: 559, Note: "Machine-code label `p4_oid_st` inside 16-Slot L1d Tri-Cache + TBN (0.29% of total 20-core samples; 39.9% of kernel)."},
								{ID: "4k_p4_shade_5_l1", Name: "p4_tc_fill", Category: "shading", Samples: 361, Note: "Machine-code label `p4_tc_fill` inside 16-Slot L1d Tri-Cache + TBN (0.19% of total 20-core samples; 25.7% of kernel)."},
								{ID: "4k_p4_shade_5_l2", Name: "p4q_tc_ok", Category: "shading", Samples: 192, Note: "Machine-code label `p4q_tc_ok` inside 16-Slot L1d Tri-Cache + TBN (0.10% of total 20-core samples; 13.7% of kernel)."},
								{ID: "4k_p4_shade_5_other", Name: "other (5 labels)", Category: "shading", Samples: 290, Note: "Remaining 5 smaller labels inside 16-Slot L1d Tri-Cache + TBN."},
							},
						},
						{ID: "4k_p4_shade_6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 512, Note: "Wave 5 6-wide tree-reduced tile depth min/max scan (p4_zscan) feeding the 2.5D light bitmask.",
							Children: []flameNode{
								{ID: "4k_p4_shade_6_l0", Name: "p4_zscan", Category: "shading", Samples: 488, Note: "Machine-code label `p4_zscan` inside 2.5D Tile Z-Cull (0.25% of total 20-core samples; 95.3% of kernel)."},
								{ID: "4k_p4_shade_6_l1", Name: "p4_zcull_lp", Category: "shading", Samples: 18, Note: "Machine-code label `p4_zcull_lp` inside 2.5D Tile Z-Cull (0.01% of total 20-core samples; 3.5% of kernel)."},
								{ID: "4k_p4_shade_6_l2", Name: "p4_zcull_nx", Category: "shading", Samples: 5, Note: "Machine-code label `p4_zcull_nx` inside 2.5D Tile Z-Cull (0.00% of total 20-core samples; 1.0% of kernel)."},
								{ID: "4k_p4_shade_6_other", Name: "other (1 labels)", Category: "shading", Samples: 1, Note: "Remaining 1 smaller labels inside 2.5D Tile Z-Cull."},
							},
						},
					},
				},
				{ID: "4k_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 48923, Note: "Super-fused post-FX stack: Bloom Stage 0 fused into Phase 5 (with whole-tile v15 dark-skip DC ZVA at 210.5 GB/s) + moving tiles of Phase 6, paired-Q GTAO, 4-texel vectorized Kawase upsample, and hoisted P7 Grade/CAS/AESE grain.",
					Children: []flameNode{
						{ID: "4k_p5_post_0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 23701, Note: "Final display pass with Wave 6 hoisted row pointers, 0xFF unoccluded GTAO fast skip, 4-load CAS, AESE+AESMC grain (38.6x vs Wang), and STNP Q stores.",
							Children: []flameNode{
								{ID: "4k_p5_post_0_l0", Name: "p7_grain_done", Category: "postfx", Samples: 9655, Note: "Machine-code label `p7_grain_done` inside P7 Grade + CAS + Grain (4.96% of total 20-core samples; 40.7% of kernel)."},
								{ID: "4k_p5_post_0_l1", Name: "p7_ca_done", Category: "postfx", Samples: 5983, Note: "Machine-code label `p7_ca_done` inside P7 Grade + CAS + Grain (3.07% of total 20-core samples; 25.2% of kernel)."},
								{ID: "4k_p5_post_0_l2", Name: "p7_bloom_done", Category: "postfx", Samples: 5878, Note: "Machine-code label `p7_bloom_done` inside P7 Grade + CAS + Grain (3.02% of total 20-core samples; 24.8% of kernel)."},
								{ID: "4k_p5_post_0_l3", Name: "p7_do_grade", Category: "postfx", Samples: 564, Note: "Machine-code label `p7_do_grade` inside P7 Grade + CAS + Grain (0.29% of total 20-core samples; 2.4% of kernel)."},
								{ID: "4k_p5_post_0_l4", Name: "p7_gtao_done", Category: "postfx", Samples: 516, Note: "Machine-code label `p7_gtao_done` inside P7 Grade + CAS + Grain (0.26% of total 20-core samples; 2.2% of kernel)."},
								{ID: "4k_p5_post_0_other", Name: "other (15 labels)", Category: "postfx", Samples: 1105, Note: "Remaining 15 smaller labels inside P7 Grade + CAS + Grain."},
							},
						},
						{ID: "4k_p5_post_1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 14267, Note: "Bit-exact 3-insn UHADD/URHADD TAA resolve super-fused with Bloom Stage 0 + whole-tile v15 dark-skip DC ZVA clear (210.5 GB/s).",
							Children: []flameNode{
								{ID: "4k_p5_post_1_l0", Name: "p5s_blend", Category: "postfx", Samples: 5080, Note: "Machine-code label `p5s_blend` inside P5 TAA + Fused Bloom0 (DC ZVA) (2.61% of total 20-core samples; 35.6% of kernel)."},
								{ID: "4k_p5_post_1_l1", Name: "p5s_x", Category: "postfx", Samples: 3883, Note: "Machine-code label `p5s_x` inside P5 TAA + Fused Bloom0 (DC ZVA) (1.99% of total 20-core samples; 27.2% of kernel)."},
								{ID: "4k_p5_post_1_l2", Name: "p5_q_move", Category: "postfx", Samples: 1375, Note: "Machine-code label `p5_q_move` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.71% of total 20-core samples; 9.6% of kernel)."},
								{ID: "4k_p5_post_1_l3", Name: "p5s_nx", Category: "postfx", Samples: 849, Note: "Machine-code label `p5s_nx` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.44% of total 20-core samples; 6.0% of kernel)."},
								{ID: "4k_p5_post_1_l4", Name: "p5_cp_32", Category: "postfx", Samples: 630, Note: "Machine-code label `p5_cp_32` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.32% of total 20-core samples; 4.4% of kernel)."},
								{ID: "4k_p5_post_1_other", Name: "other (24 labels)", Category: "postfx", Samples: 2450, Note: "Remaining 24 smaller labels inside P5 TAA + Fused Bloom0 (DC ZVA)."},
							},
						},
						{ID: "4k_p5_post_2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 5844, Note: "Wave 3 paired LDP Q horizon-based AO with 4-tile (128 B) cache-isolated cluster interleave eliminating OFF_GTAO_HALF false sharing.",
							Children: []flameNode{
								{ID: "4k_p5_post_2_l0", Name: "p9_tap", Category: "postfx", Samples: 5171, Note: "Machine-code label `p9_tap` inside P9 Tiled GTAO (2.65% of total 20-core samples; 88.5% of kernel)."},
								{ID: "4k_p5_post_2_l1", Name: "p9_skip8", Category: "postfx", Samples: 355, Note: "Machine-code label `p9_skip8` inside P9 Tiled GTAO (0.18% of total 20-core samples; 6.1% of kernel)."},
								{ID: "4k_p5_post_2_l2", Name: "p9_x", Category: "postfx", Samples: 262, Note: "Machine-code label `p9_x` inside P9 Tiled GTAO (0.13% of total 20-core samples; 4.5% of kernel)."},
								{ID: "4k_p5_post_2_other", Name: "other (4 labels)", Category: "postfx", Samples: 56, Note: "Remaining 4 smaller labels inside P9 Tiled GTAO."},
							},
						},
						{ID: "4k_p5_post_3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 3701, Note: "Wave 5 4-output-texel vectorized Kawase upsample with zero-write skip (-30% 4K P10_b4) & RGBA16F downsample.",
							Children: []flameNode{
								{ID: "4k_p5_post_3_l0", Name: "p10_dn_x", Category: "postfx", Samples: 1706, Note: "Machine-code label `p10_dn_x` inside P10 Kawase Bloom (0.88% of total 20-core samples; 46.1% of kernel)."},
								{ID: "4k_p5_post_3_l1", Name: "p10_up_x", Category: "postfx", Samples: 1622, Note: "Machine-code label `p10_up_x` inside P10 Kawase Bloom (0.83% of total 20-core samples; 43.8% of kernel)."},
								{ID: "4k_p5_post_3_l2", Name: "p10_dn_1", Category: "postfx", Samples: 139, Note: "Machine-code label `p10_dn_1` inside P10 Kawase Bloom (0.07% of total 20-core samples; 3.8% of kernel)."},
								{ID: "4k_p5_post_3_other", Name: "other (12 labels)", Category: "postfx", Samples: 234, Note: "Remaining 12 smaller labels inside P10 Kawase Bloom."},
							},
						},
						{ID: "4k_p5_post_4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 1410, Note: "180-deg velocity-guided motion blur super-fused with bloom0_one_tile for moving tiles so separate P10 Stage-0 barrier is eliminated.",
							Children: []flameNode{
								{ID: "4k_p5_post_4_l0", Name: "p6_q_nz", Category: "postfx", Samples: 253, Note: "Machine-code label `p6_q_nz` inside P6 Motion Blur + Fused Bloom0 (0.13% of total 20-core samples; 17.9% of kernel)."},
								{ID: "4k_p5_post_4_l1", Name: "p6_q_div9", Category: "postfx", Samples: 217, Note: "Machine-code label `p6_q_div9` inside P6 Motion Blur + Fused Bloom0 (0.11% of total 20-core samples; 15.4% of kernel)."},
								{ID: "4k_p5_post_4_l2", Name: "p6_x", Category: "postfx", Samples: 211, Note: "Machine-code label `p6_x` inside P6 Motion Blur + Fused Bloom0 (0.11% of total 20-core samples; 15.0% of kernel)."},
								{ID: "4k_p5_post_4_other", Name: "other (36 labels)", Category: "postfx", Samples: 729, Note: "Remaining 36 smaller labels inside P6 Motion Blur + Fused Bloom0."},
							},
						},
					},
				},
				{ID: "4k_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 27772, Note: "4-Mode Heterogeneous DSU Dispatcher & batched ST_ITEMS_DONE barrier: intentionally parks 10x A725 cores during small <=128-tile passes at 720p (avoiding 220.1 ns C0<->C1 bounces), then lights up all 20 cores at 4K (cutting sync 2.62x to 14.09%).",
					Children: []flameNode{
						{ID: "4k_sync_bar_0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 21605, Note: "Wait-loop spin (wl_spin), batched ST_ITEMS_DONE (1 LDADDAL/thread/phase), and 4-mode heterogeneous DSU work-claiming.",
							Children: []flameNode{
								{ID: "4k_sync_bar_0_l0", Name: "wl_spin", Category: "sync", Samples: 20252, Note: "Machine-code label `wl_spin` inside Ticket Barrier & DSU Dispatch (10.40% of total 20-core samples; 93.7% of kernel)."},
								{ID: "4k_sync_bar_0_l1", Name: "cwi_do_cas", Category: "sync", Samples: 585, Note: "Machine-code label `cwi_do_cas` inside Ticket Barrier & DSU Dispatch (0.30% of total 20-core samples; 2.7% of kernel)."},
								{ID: "4k_sync_bar_0_l2", Name: "dp_wait", Category: "sync", Samples: 286, Note: "Machine-code label `dp_wait` inside Ticket Barrier & DSU Dispatch (0.15% of total 20-core samples; 1.3% of kernel)."},
								{ID: "4k_sync_bar_0_l3", Name: "cwi_retry", Category: "sync", Samples: 242, Note: "Machine-code label `cwi_retry` inside Ticket Barrier & DSU Dispatch (0.12% of total 20-core samples; 1.1% of kernel)."},
								{ID: "4k_sync_bar_0_l4", Name: "clm_ok_5", Category: "sync", Samples: 142, Note: "Machine-code label `clm_ok_5` inside Ticket Barrier & DSU Dispatch (0.07% of total 20-core samples; 0.7% of kernel)."},
								{ID: "4k_sync_bar_0_other", Name: "other (13 labels)", Category: "sync", Samples: 98, Note: "Remaining 13 smaller labels inside Ticket Barrier & DSU Dispatch."},
							},
						},
						{ID: "4k_sync_bar_1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 6167, Note: "Windows 11 ARM64 WaitOnAddress / WakeByAddressAll kernel sleep when A725 cores park during X925-only phases.",
							Children: []flameNode{
								{ID: "4k_sync_bar_1_l0", Name: "<win32_kernel_or_host>", Category: "sync", Samples: 6167, Note: "Machine-code label `<win32_kernel_or_host>` inside Win32 Futex / Syscall (3.17% of total 20-core samples; 100.0% of kernel)."},
							},
						},
					},
				},
				{ID: "4k_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 11765, Note: "8-pixel (2x4) paired LDP/STP Q V-Buffer triangle rasterizer (p4_vx8) halving inner-loop branches and saturating X925's 4x 128-bit L1 load/store pipes.",
					Children: []flameNode{
						{ID: "4k_p4_rast_0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 11765, Note: "Wave 2 8-pixel paired LDP/STP Q V-Buffer rasterizer (p4_vx8) + fast L1d tile clear.",
							Children: []flameNode{
								{ID: "4k_p4_rast_0_l0", Name: "p4_vx8", Category: "raster", Samples: 10880, Note: "Machine-code label `p4_vx8` inside V-Buffer 2x4 Paired-Q Raster (5.59% of total 20-core samples; 92.5% of kernel)."},
								{ID: "4k_p4_rast_0_l1", Name: "p4_vx", Category: "raster", Samples: 601, Note: "Machine-code label `p4_vx` inside V-Buffer 2x4 Paired-Q Raster (0.31% of total 20-core samples; 5.1% of kernel)."},
								{ID: "4k_p4_rast_0_l2", Name: "p4_clr_l1", Category: "raster", Samples: 280, Note: "Machine-code label `p4_clr_l1` inside V-Buffer 2x4 Paired-Q Raster (0.14% of total 20-core samples; 2.4% of kernel)."},
								{ID: "4k_p4_rast_0_l3", Name: "p4_tile_done", Category: "raster", Samples: 4, Note: "Machine-code label `p4_tile_done` inside V-Buffer 2x4 Paired-Q Raster (0.00% of total 20-core samples; 0.0% of kernel)."},
							},
						},
					},
				},
				{ID: "4k_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 1526, Note: "Pinned exclusively to Cluster 1's 5x Cortex-X925 (16 MiB L3) so vertex transform, skeletal skinning, 64x64 tile binning, and 64-band shadow raster never pay the 220.1 ns C0<->C1 fabric hop.",
					Children: []flameNode{
						{ID: "4k_p13_geom_0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 896, Note: "5-core C1 X925 (16 MiB L3) 64x64 tile binning with zero cross-cluster atomic contention.",
							Children: []flameNode{
								{ID: "4k_p13_geom_0_l0", Name: "p2_flush_tiles_lp", Category: "geom", Samples: 230, Note: "Machine-code label `p2_flush_tiles_lp` inside P2 64x64 Tile Binning (0.12% of total 20-core samples; 25.7% of kernel)."},
								{ID: "4k_p13_geom_0_l1", Name: "p2_flush_tiles_nx", Category: "geom", Samples: 201, Note: "Machine-code label `p2_flush_tiles_nx` inside P2 64x64 Tile Binning (0.10% of total 20-core samples; 22.4% of kernel)."},
								{ID: "4k_p13_geom_0_l2", Name: "p2_bin_ready", Category: "geom", Samples: 85, Note: "Machine-code label `p2_bin_ready` inside P2 64x64 Tile Binning (0.04% of total 20-core samples; 9.5% of kernel)."},
								{ID: "4k_p13_geom_0_other", Name: "other (30 labels)", Category: "geom", Samples: 380, Note: "Remaining 30 smaller labels inside P2 64x64 Tile Binning."},
							},
						},
						{ID: "4k_p13_geom_1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 401, Note: "5-core C1 X925 (16 MiB L3) vertex transform, fused 4-wide NEON skeletal skinning, and 3D near-plane clipping.",
							Children: []flameNode{
								{ID: "4k_p13_geom_1_l0", Name: "p1_fps_vtx", Category: "geom", Samples: 76, Note: "Machine-code label `p1_fps_vtx` inside P1 Vertex + Skin + Clip (0.04% of total 20-core samples; 19.0% of kernel)."},
								{ID: "4k_p13_geom_1_l1", Name: "skf_norm", Category: "geom", Samples: 53, Note: "Machine-code label `skf_norm` inside P1 Vertex + Skin + Clip (0.03% of total 20-core samples; 13.2% of kernel)."},
								{ID: "4k_p13_geom_1_l2", Name: "p1_fvm_prj", Category: "geom", Samples: 41, Note: "Machine-code label `p1_fvm_prj` inside P1 Vertex + Skin + Clip (0.02% of total 20-core samples; 10.2% of kernel)."},
								{ID: "4k_p13_geom_1_other", Name: "other (20 labels)", Category: "geom", Samples: 231, Note: "Remaining 20 smaller labels inside P1 Vertex + Skin + Clip."},
							},
						},
						{ID: "4k_p13_geom_2", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 212, Note: "5-core C1 X925 (16 MiB L3) 64-band shadow depth rasterization.",
							Children: []flameNode{
								{ID: "4k_p13_geom_2_l0", Name: "p3_cb_lp", Category: "geom", Samples: 106, Note: "Machine-code label `p3_cb_lp` inside P3 64-Band Shadow Map (0.05% of total 20-core samples; 50.0% of kernel)."},
								{ID: "4k_p13_geom_2_l1", Name: "p3_tri", Category: "geom", Samples: 74, Note: "Machine-code label `p3_tri` inside P3 64-Band Shadow Map (0.04% of total 20-core samples; 34.9% of kernel)."},
								{ID: "4k_p13_geom_2_l2", Name: "p3_rx", Category: "geom", Samples: 31, Note: "Machine-code label `p3_rx` inside P3 64-Band Shadow Map (0.02% of total 20-core samples; 14.6% of kernel)."},
								{ID: "4k_p13_geom_2_other", Name: "other (1 labels)", Category: "geom", Samples: 1, Note: "Remaining 1 smaller labels inside P3 64-Band Shadow Map."},
							},
						},
						{ID: "4k_p13_geom_3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 17, Note: "Per-frame setup, Jolt NEON rigid-body physics, 24-register Lua JIT, and HUD overlay (<0.01% of total silicon time).",
							Children: []flameNode{
								{ID: "4k_p13_geom_3_l0", Name: "run_phase_work", Category: "geom", Samples: 4, Note: "Machine-code label `run_phase_work` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 23.5% of kernel)."},
								{ID: "4k_p13_geom_3_l1", Name: "wl_wake", Category: "geom", Samples: 2, Note: "Machine-code label `wl_wake` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 11.8% of kernel)."},
								{ID: "4k_p13_geom_3_l2", Name: "phase4_tiles", Category: "geom", Samples: 2, Note: "Machine-code label `phase4_tiles` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 11.8% of kernel)."},
								{ID: "4k_p13_geom_3_other", Name: "other (9 labels)", Category: "geom", Samples: 9, Note: "Remaining 9 smaller labels inside P0 Setup / Physics / HUD."},
							},
						},
					},
				},
			},
		},
		ByCluster: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon by DSU Cluster (4K UHD Ultra · 62 FPS · 16.06 ms)", Category: "root", Samples: 194800,
			Note: "Cluster-sharded breakdown exposing our 4-Mode Heterogeneous DSU Scheduler across C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "4k_c1_x925", Name: "Cluster 1 · 5× Cortex-X925 (16 MiB L3)", Category: "cluster1", Samples: 48700, Note: "Primary 5-core Cortex-X925 cluster (16 MiB L3): handles 100% of 5-core P1–P3 geometry/binning/shadow, 10-core Post-FX at 720p, and all-20-core P4 TBDR shading & 4K Post-FX.",
					Children: []flameNode{
						{ID: "4k_c1_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 26810, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Shading (TBDR): 55.1% of cluster time (13.76% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 14457, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 29.7% of this cluster's time (7.42% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 5460, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 8W FP16 ACES + Pack: 11.2% of this cluster's time (2.80% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 2632, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.4% of this cluster's time (1.35% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 2049, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 4.2% of this cluster's time (1.05% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1737, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.6% of this cluster's time (0.89% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 370, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.8% of this cluster's time (0.19% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 105, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.05% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 14046, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P5–P10 · Post-FX: 28.8% of cluster time (7.21% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 6008, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P7 Grade + CAS + Grain: 12.3% of this cluster's time (3.08% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3905, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 8.0% of this cluster's time (2.00% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k2", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 2118, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P10 Kawase Bloom: 4.3% of this cluster's time (1.09% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k3", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1315, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P9 Tiled GTAO: 2.7% of this cluster's time (0.68% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 700, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.4% of this cluster's time (0.36% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 3607, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> Sync / Barrier & Idle: 7.4% of cluster time (1.85% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 2483, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 5.1% of this cluster's time (1.27% of 20-core total)."},
								{ID: "4k_c1_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1124, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Win32 Futex / Syscall: 2.3% of this cluster's time (0.58% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 2724, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Raster (V-Buffer): 5.6% of cluster time (1.40% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 2724, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 5.6% of this cluster's time (1.40% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 1513, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P1–P3 · Geom & Shadow: 3.1% of cluster time (0.78% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 889, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P2 64x64 Tile Binning: 1.8% of this cluster's time (0.46% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 400, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P1 Vertex + Skin + Clip: 0.8% of this cluster's time (0.21% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k2", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 212, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P3 64-Band Shadow Map: 0.4% of this cluster's time (0.11% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 12, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.01% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c0_x925", Name: "Cluster 0 · 5× Cortex-X925 (8 MiB L3)", Category: "cluster2", Samples: 48700, Note: "Secondary 5-core Cortex-X925 cluster (8 MiB L3): joins P4 TBDR shading and 10-core Post-FX, skipping C1-local P1–P3 to avoid 220.1 ns cross-cluster L3 bounces.",
					Children: []flameNode{
						{ID: "4k_c0_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 26622, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Shading (TBDR): 54.7% of cluster time (13.67% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 14663, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 30.1% of this cluster's time (7.53% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 5240, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 8W FP16 ACES + Pack: 10.8% of this cluster's time (2.69% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 2554, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.2% of this cluster's time (1.31% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 1907, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 3.9% of this cluster's time (0.98% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1775, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.6% of this cluster's time (0.91% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 376, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.8% of this cluster's time (0.19% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 107, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.05% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 13336, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P5–P10 · Post-FX: 27.4% of cluster time (6.85% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5939, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P7 Grade + CAS + Grain: 12.2% of this cluster's time (3.05% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3725, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 7.6% of this cluster's time (1.91% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k2", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1579, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P10 Kawase Bloom: 3.2% of this cluster's time (0.81% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k3", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1385, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P9 Tiled GTAO: 2.8% of this cluster's time (0.71% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 708, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.5% of this cluster's time (0.36% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 6052, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> Sync / Barrier & Idle: 12.4% of cluster time (3.11% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 3906, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 8.0% of this cluster's time (2.01% of 20-core total)."},
								{ID: "4k_c0_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 2146, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Win32 Futex / Syscall: 4.4% of this cluster's time (1.10% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 2686, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Raster (V-Buffer): 5.5% of cluster time (1.38% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 2686, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 5.5% of this cluster's time (1.38% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 4, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p13_geom_k0", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_x925_p13_geom_k1", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c1_a725", Name: "Cluster 1 · 5× Cortex-A725 (16 MiB L3)", Category: "cluster0", Samples: 48700, Note: "Efficiency 5-core Cortex-A725 cluster sharing C1's 16 MiB L3: joins heavy P4 TBDR shading (and 4K Post-FX), yields small <=128-tile passes to X925, and bows out on the last 8 items via Anti-A725-Tail Guard.",
					Children: []flameNode{
						{ID: "4k_c1_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 25294, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Shading (TBDR): 51.9% of cluster time (12.98% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 14880, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 30.6% of this cluster's time (7.64% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 4739, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 9.7% of this cluster's time (2.43% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k2", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1953, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 4.0% of this cluster's time (1.00% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k3", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1685, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 8W FP16 ACES + Pack: 3.5% of this cluster's time (0.86% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k4", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1585, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.3% of this cluster's time (0.81% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 303, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.6% of this cluster's time (0.16% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 149, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 2.5D Tile Z-Cull: 0.3% of this cluster's time (0.08% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10737, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P5–P10 · Post-FX: 22.0% of cluster time (5.51% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5891, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P7 Grade + CAS + Grain: 12.1% of this cluster's time (3.02% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3252, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 6.7% of this cluster's time (1.67% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1591, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P9 Tiled GTAO: 3.3% of this cluster's time (0.82% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 3, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 9519, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> Sync / Barrier & Idle: 19.5% of cluster time (4.89% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 7881, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 16.2% of this cluster's time (4.05% of 20-core total)."},
								{ID: "4k_c1_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1638, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Win32 Futex / Syscall: 3.4% of this cluster's time (0.84% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3144, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Raster (V-Buffer): 6.5% of cluster time (1.61% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3144, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 6.5% of this cluster's time (1.61% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 6, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 3, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c1_a725_p13_geom_k1", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 2, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c1_a725_p13_geom_k2", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c0_a725", Name: "Cluster 0 · 5× Cortex-A725 (8 MiB L3)", Category: "cluster0", Samples: 48700, Note: "Efficiency 5-core Cortex-A725 cluster sharing C0's 8 MiB L3: joins all-20-core P4 TBDR shading & 4K Post-FX with 4-tile (128 B) cache-isolated interleave eliminating OFF_GTAO_HALF false sharing.",
					Children: []flameNode{
						{ID: "4k_c0_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 26088, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Shading (TBDR): 53.6% of cluster time (13.39% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 15238, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 31.3% of this cluster's time (7.82% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 4804, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 9.9% of this cluster's time (2.47% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k2", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1923, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.9% of this cluster's time (0.99% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1840, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.8% of this cluster's time (0.94% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k4", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1779, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 8W FP16 ACES + Pack: 3.7% of this cluster's time (0.91% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 353, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.7% of this cluster's time (0.18% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 151, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 2.5D Tile Z-Cull: 0.3% of this cluster's time (0.08% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10804, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P5–P10 · Post-FX: 22.2% of cluster time (5.55% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5863, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P7 Grade + CAS + Grain: 12.0% of this cluster's time (3.01% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3385, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 7.0% of this cluster's time (1.74% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1553, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P9 Tiled GTAO: 3.2% of this cluster's time (0.80% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k3", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k4", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 8594, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> Sync / Barrier & Idle: 17.6% of cluster time (4.41% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 7335, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 15.1% of this cluster's time (3.77% of 20-core total)."},
								{ID: "4k_c0_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1259, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Win32 Futex / Syscall: 2.6% of this cluster's time (0.65% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3211, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Raster (V-Buffer): 6.6% of cluster time (1.65% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3211, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 6.6% of this cluster's time (1.65% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 3, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_a725_p13_geom_k1", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
			},
		},
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 2, Values: []float64{2.82, 2.74, 2.72, 2.73, 2.75, 2.76, 2.71, 2.73, 2.73, 2.74, 2.60, 2.59, 2.58, 2.60, 2.61, 2.67, 2.68, 2.68, 2.68, 2.69}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 4, Values: []float64{1.45, 1.42, 1.45, 1.45, 1.44, 1.38, 1.37, 1.36, 1.37, 1.36, 1.10, 1.10, 1.11, 1.10, 1.10, 1.11, 1.11, 1.11, 1.10, 1.11}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 7, Values: []float64{0.28, 0.27, 0.29, 0.29, 0.27, 0.26, 0.30, 0.28, 0.28, 0.26, 0.31, 0.32, 0.34, 0.32, 0.32, 0.34, 0.33, 0.33, 0.33, 0.32}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 3, Values: []float64{0.17, 0.15, 0.16, 0.15, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "sync", Name: kit.Lit("Sync / Barrier & Idle"), Slot: 8, Values: []float64{0.29, 0.41, 0.38, 0.39, 0.39, 0.60, 0.62, 0.63, 0.62, 0.63, 0.99, 0.99, 0.96, 0.97, 0.97, 0.88, 0.88, 0.88, 0.89, 0.88}},
		},
	},
}

func n1xFlamegraphSection(ctx context.Context) h.Node { return n1xFlamegraph(ctx, false) }

// n1xFlamegraph is the flamegraph with its controls. Nested, it sits in a tab of a section
// that already has a heading, so its own is one level down.
func n1xFlamegraph(ctx context.Context, nested bool) h.Node {
	pad, level, id := &sectionPadStyle, 2, "n1x-flamegraph"
	if nested {
		pad, level, id = &nestedStyle, 3, "n1x-flamegraph-tab"
	}
	workloadSig := rx.New("720p")
	modeSig := rx.New("merged")
	zoomSig := rx.New("root")
	selectedSig := rx.New("root")

	activeWorkload := func(t *rx.Track) flameWorkload {
		k := workloadSig.Get(t)
		if wl, ok := n1xFlameWorkloads[k]; ok {
			return wl
		}
		return n1xFlameWorkloads["720p"]
	}

	viewModelGetter := func(t *rx.Track) []flameViewModel {
		wl := activeWorkload(t)
		root := wl.Merged
		modeLabel := "MERGED 20-CORE CALL TREE (PHASE -> KERNEL -> HEX LABEL)"
		if modeSig.Get(t) == "cluster" {
			root = wl.ByCluster
			modeLabel = "DSU CLUSTER-SHARDED (C1/C0 X925 · C1/C0 A725)"
		}
		rects, _ := layoutFlameRects(root, zoomSig.Get(t), selectedSig.Get(t), wl.Total, wl.FrameMS)
		caption := fmt.Sprintf("20-CORE N1X PC-SAMPLED FLAMEGRAPH · %s · %s · CLICK ANY BAR TO ZOOM", strings.ToUpper(wl.Label), modeLabel)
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

	legendBar := h.Div(
		flameLegendStyle.Sheet(),
		legendSwatch(&swatchShading, "P4 · Shading (TBDR)"),
		legendSwatch(&swatchPostFX, "P5–P10 · Post-FX"),
		legendSwatch(&swatchRaster, "P4 · Raster (V-Buffer)"),
		legendSwatch(&swatchGeom, "P1–P3 · Geom & Shadow"),
		legendSwatch(&swatchSync, "Sync / Barrier & Idle"),
		legendSwatch(&swatchPrime, "Cortex-X925 (C1 16M / C0 8M L3)"),
		legendSwatch(&swatchPerf, "Cortex-A725 (C1 16M / C0 8M L3)"),
	)

	controls := h.Div(
		flameControlsStyle.Sheet(),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Wrap: true, Joined: true,
			Common: kit.Common{ID: "n1x-flame-workload", Size: kit.SizeSm},
			Label:  kit.Lit("N1X Workload Resolution"),
			Value:  workloadSig,
			Options: []kit.Option{
				{Value: "720p", Label: kit.Lit("720p Ultra (362 FPS · 93.7k Samples)")},
				{Value: "4k", Label: kit.Lit("4K UHD Ultra (62 FPS · 194.8k Samples)")},
			},
			OnChange: func(v string) {
				workloadSig.Set(v)
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
		kit.Segmented(ctx, kit.SegmentedOpts{
			Wrap: true, Joined: true,
			Common: kit.Common{ID: "n1x-flame-hierarchy", Size: kit.SizeSm},
			Label:  kit.Lit("Flamegraph Hierarchy Mode"),
			Value:  modeSig,
			Options: []kit.Option{
				{Value: "merged", Label: kit.Lit("Merged 20-Core Call Tree")},
				{Value: "cluster", Label: kit.Lit("By DSU Cluster (C1/C0 X925 · A725)")},
			},
			OnChange: func(v string) {
				modeSig.Set(v)
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
		kit.Button(ctx, kit.ButtonOpts{
			Common:  kit.Common{ID: "n1x-flame-reset", Size: kit.SizeSm},
			Label:   kit.Lit("Reset Zoom (100%)"),
			Variant: kit.Outline,
			OnClick: func() {
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
	)

	flameSVG := frame("Interactive 20-Core NVIDIA RTX Spark N1X AArch64 Compute Flamegraph",
		h.ForValues(viewModelGetter, func(_ context.Context, vm flameViewModel) h.Node {
			svgItems := []h.Item{
				svgFullStyle.Sheet(),
				h.ViewBox("0 0 1160 264"),
				h.Attr("role", "img"),
				h.Attr("aria-label", "Interactive 20-Core NVIDIA RTX Spark N1X AArch64 Compute Flamegraph"),
				h.Elem("text",
					h.Attr("x", "16"),
					h.Attr("y", "24"),
					h.Attr("fill", "var(--fw-muted)"),
					h.Attr("font-size", "11.5"),
					h.Attr("font-family", "var(--fw-font-code)"),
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
				tooltip := fmt.Sprintf("%s\n%.2f%% of total 20-core time (%.1f%% of parent)\n%d / %d AArch64 PC samples (~%.2f ms/frame)\nClick to zoom",
					r.Name, pctTotal, pctParent, r.Samples, r.Total, msShare)

				frameID := r.ID
				gItems := []h.Item{
					clickableStyle.Sheet(),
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
						h.Attr("fill", "var(--n3d-ink)"),
						h.Attr("font-size", "11.5"),
						h.Attr("font-weight", svgSemibold),
						h.Attr("font-family", "var(--fw-font-body)"),
						h.T(label),
					))
				}
				svgItems = append(svgItems, h.G(gItems...))
			}

			return h.Svg(svgItems...)
		}),
	)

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
					return fmt.Sprintf("%.2f%% of total 20-core time", 100.0*float64(r.Samples)/float64(r.Total))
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
					return fmt.Sprintf("%s / %s PC samples (~%.2f ms/frame)", formatIntCommas(r.Samples), formatIntCommas(r.Total), r.FrameMS*float64(r.Samples)/float64(r.Total))
				}),
			),
		),
		h.P(
			mutedNoteStyle.Sheet(),
			h.Text(func(t *rx.Track) string { return selectedRectGetter(t).Note }),
		),
	)

	perCoreChart := charts.Bar(ctx, charts.BarOpts{
		Title: kit.Fn(func(t *rx.Track) string {
			wl := activeWorkload(t)
			return fmt.Sprintf("Per-Thread Compute Share Across All 20 N1X Cores (t0–t19 · %s)", wl.Label)
		}),
		Labels: func(*rx.Track) []kit.Text { return n1xThread20Labels },
		Series: func(t *rx.Track) []charts.Values {
			return activeWorkload(t).PerCPUData
		},
		Stacked:       true,
		ShowValues:    false,
		DataToggle:    true,
		Legend:        charts.LegendBottom,
		CategoryTitle: kit.Lit("Pinned worker (C1 16 MiB L3 vs C0 8 MiB L3 · X925 + A725)"),
		ValueTitle:    kit.Lit("Share of Total 20-Core PC Samples (%)"),
		FormatValue:   func(v float64) string { return fmt.Sprintf("%.2f%%", v) },
	})

	return h.Section(
		h.ID(id),
		pad.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Title:        kit.Lit("Live-Sampled NVIDIA RTX Spark N1X Silicon Flamegraph (288,520 PC Samples · 8dd4859)"),
						Lead:         kit.Lit("Captured directly across all 20 pinned AArch64 worker threads on Windows 11 ARM64 (93,720 samples at 720p Ultra + 194,800 samples at 4K UHD Ultra) and symbolized against all 1,479 machine-code labels in neon3d_n1x.hex. Click any bar to zoom in, toggle 720p vs 4K UHD, or inspect the 4-cluster DSU view."),
						HeadingLevel: level,
					})
				},
				func(_ context.Context) h.Node { return controls },
				func(_ context.Context) h.Node { return legendBar },
				func(_ context.Context) h.Node { return flameSVG },
				func(_ context.Context) h.Node { return inspector },
				func(_ context.Context) h.Node { return perCoreChart },
				func(ctx context.Context) h.Node {
					return widgets.Callout(ctx, widgets.CalloutOpts{
						Variant: widgets.CalloutTint,
						Tone:    widgets.ToneInfo,
						Title:   kit.Lit("Three Empirical Proofs Revealed by the 20-Core N1X Flamegraph (8dd4859)"),
						Body:    calloutClauses("(1) 4-Mode Heterogeneous DSU Dispatcher in Action: In the 720p per-core chart, C1 X925 (t0-t4) absorbs 100% of P1-P3 geometry inside its 16 MiB L3, C0 X925 (t5-t9) joins Post-FX, and the 10x A725 cores intentionally stay parked during <=128-tile Post-FX to avoid 220.1 ns C0<->C1 bounces — then ALL 20 cores ignite at 4K UHD (62 FPS)! (2) 2.58x Sync Collapse at 4K: Sync/Idle drops from 36.76% at 720p down to 14.26% at 4K (85.74% active 20-core compute). (3) Merged Flamegraph Wins Verified in Silicon: OFF_DEPTH_HALF cut P9 Tiled GTAO from 4.67% to 3.00% at 4K, linear-VFADD p4_vx8 cut P4 Raster from 6.81% to 6.04%, and Wave 4 Same-Texel PCF holds Shadows to just 3.15% at 720p / 3.79% at 4K."),
					})
				},
			},
		}),
	)
}
