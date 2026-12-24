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
		Key: "720p", Label: "720p Ultra · 319 FPS · 3.13 ms", Summary: "1280x720 --fx-ultra -j 20 · 104,320 steady-state 20-core AArch64 PC samples",
		Total: 104320, FrameMS: 3.13, FPS: 319,
		Merged: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon (10x X925 + 10x A725 · 720p Ultra · 319 FPS · 3.13 ms)", Category: "root", Samples: 104320,
			Note: "Steady-state 20-core AArch64 PC profile (1280x720 --fx-ultra -j 20 · 104,320 steady-state AArch64 PC samples across all 20 pinned threads) across 4 pinned clusters: C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "720p_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 48292, Note: "64x64 L1d-resident TBDR tile shading on N1X: 6-pipe Cortex-X925 NEON/SVE2 LD1W/LD1B hardware gathers (3.02x), FRECPE/FRSQRTE+1-NR replacing 0.25/c FDIV/FSQRT, dual-light 6-wide lockstep, Same-Texel Single-Load 4x4 PCF fast path, and 8W FP16 ACES.",
					Children: []flameNode{
						{ID: "720p_p4_shade_0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 26729, Note: "Core 4-wide NEON SoA material evaluation using SVE2 PTRUE + LD1W/LD1B hardware gathers across all texture & mip sites (3.02x vs scalar UMOV+LDR+INS) and FRECPE/FRSQRTE+1-NR.",
							Children: []flameNode{
								{ID: "720p_p4_shade_0_l0", Name: "p4q_2k_pt", Category: "shading", Samples: 4893, Note: "Machine-code label `p4q_2k_pt` inside 4-Wide SoA PBR + SVE2 Gather (4.69% of total 20-core samples; 18.3% of kernel)."},
								{ID: "720p_p4_shade_0_l1", Name: "p4q_nobump", Category: "shading", Samples: 3054, Note: "Machine-code label `p4q_nobump` inside 4-Wide SoA PBR + SVE2 Gather (2.93% of total 20-core samples; 11.4% of kernel)."},
								{ID: "720p_p4_shade_0_l2", Name: "p4q_tx_mip", Category: "shading", Samples: 2734, Note: "Machine-code label `p4q_tx_mip` inside 4-Wide SoA PBR + SVE2 Gather (2.62% of total 20-core samples; 10.2% of kernel)."},
								{ID: "720p_p4_shade_0_l3", Name: "p4q_ndotl_clamp", Category: "shading", Samples: 1119, Note: "Machine-code label `p4q_ndotl_clamp` inside 4-Wide SoA PBR + SVE2 Gather (1.07% of total 20-core samples; 4.2% of kernel)."},
								{ID: "720p_p4_shade_0_l4", Name: "p4q_px_ok", Category: "shading", Samples: 1038, Note: "Machine-code label `p4q_px_ok` inside 4-Wide SoA PBR + SVE2 Gather (1.00% of total 20-core samples; 3.9% of kernel)."},
								{ID: "720p_p4_shade_0_other", Name: "other (58 labels)", Category: "shading", Samples: 13891, Note: "Remaining 58 smaller labels inside 4-Wide SoA PBR + SVE2 Gather."},
							},
						},
						{ID: "720p_p4_shade_1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 7029, Note: "8-wide IEEE FP16 (.8H) ACES filmic tonemapping and sRGB pack exploiting X925's 6-pipe 48 FP16 FMA/c array.",
							Children: []flameNode{
								{ID: "720p_p4_shade_1_l0", Name: "p4q8_aces", Category: "shading", Samples: 4247, Note: "Machine-code label `p4q8_aces` inside 8W FP16 ACES + Pack (4.07% of total 20-core samples; 60.4% of kernel)."},
								{ID: "720p_p4_shade_1_l1", Name: "p4q_aces", Category: "shading", Samples: 2782, Note: "Machine-code label `p4q_aces` inside 8W FP16 ACES + Pack (2.67% of total 20-core samples; 39.6% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_2", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 5425, Note: "Wave 5 dual-light 6-wide lockstep (w5 == 15) + 2.5D Z-band culled lighting loop filling all 6 X925 FP32 FMLA pipes simultaneously.",
							Children: []flameNode{
								{ID: "720p_p4_shade_2_l0", Name: "p4q_dl_nospot", Category: "shading", Samples: 2777, Note: "Machine-code label `p4q_dl_nospot` inside Tiled Lights (Dual-Light 6W) (2.66% of total 20-core samples; 51.2% of kernel)."},
								{ID: "720p_p4_shade_2_l1", Name: "p4q_dl_grp", Category: "shading", Samples: 1307, Note: "Machine-code label `p4q_dl_grp` inside Tiled Lights (Dual-Light 6W) (1.25% of total 20-core samples; 24.1% of kernel)."},
								{ID: "720p_p4_shade_2_l2", Name: "p4q_dl_gnext", Category: "shading", Samples: 876, Note: "Machine-code label `p4q_dl_gnext` inside Tiled Lights (Dual-Light 6W) (0.84% of total 20-core samples; 16.1% of kernel)."},
								{ID: "720p_p4_shade_2_l3", Name: "p4q_lights", Category: "shading", Samples: 193, Note: "Machine-code label `p4q_lights` inside Tiled Lights (Dual-Light 6W) (0.19% of total 20-core samples; 3.6% of kernel)."},
								{ID: "720p_p4_shade_2_l4", Name: "p4q_dl_l1", Category: "shading", Samples: 117, Note: "Machine-code label `p4q_dl_l1` inside Tiled Lights (Dual-Light 6W) (0.11% of total 20-core samples; 2.2% of kernel)."},
								{ID: "720p_p4_shade_2_other", Name: "other (3 labels)", Category: "shading", Samples: 155, Note: "Remaining 3 smaller labels inside Tiled Lights (Dual-Light 6W)."},
							},
						},
						{ID: "720p_p4_shade_3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 4321, Note: "Wave 2 SVE2 LD1B direct SoA octahedral HDRI lookup eliminating 4-lane VTRN transpose overhead.",
							Children: []flameNode{
								{ID: "720p_p4_shade_3_l0", Name: "p4q_hdri", Category: "shading", Samples: 4321, Note: "Machine-code label `p4q_hdri` inside IBL / Octant HDRI (SVE2 SoA) (4.14% of total 20-core samples; 100.0% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 3261, Note: "Wave 4 Same-Texel Single-Load 4x4 PCF fast path (all-lit/all-shadowed box reject in 18 insns + Wave 8b single-FMOV check) slashing sample_shadow_pcf to <1.6%.",
							Children: []flameNode{
								{ID: "720p_p4_shade_4_l0", Name: "sample_shadow_pcf", Category: "shading", Samples: 1624, Note: "Machine-code label `sample_shadow_pcf` inside Shadows (Same-Texel + 4x4 PCF) (1.56% of total 20-core samples; 49.8% of kernel)."},
								{ID: "720p_p4_shade_4_l1", Name: "p4q_do_pcf", Category: "shading", Samples: 991, Note: "Machine-code label `p4q_do_pcf` inside Shadows (Same-Texel + 4x4 PCF) (0.95% of total 20-core samples; 30.4% of kernel)."},
								{ID: "720p_p4_shade_4_l2", Name: "p4q_shadow", Category: "shading", Samples: 646, Note: "Machine-code label `p4q_shadow` inside Shadows (Same-Texel + 4x4 PCF) (0.62% of total 20-core samples; 19.8% of kernel)."},
							},
						},
						{ID: "720p_p4_shade_5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 1342, Note: "16-slot direct-mapped L1d triangle plane-equation cache + Wave 5 p4q_tri8 fast entry and fast_rcp fill.",
							Children: []flameNode{
								{ID: "720p_p4_shade_5_l0", Name: "p4_oid_st", Category: "shading", Samples: 753, Note: "Machine-code label `p4_oid_st` inside 16-Slot L1d Tri-Cache + TBN (0.72% of total 20-core samples; 56.1% of kernel)."},
								{ID: "720p_p4_shade_5_l1", Name: "p4_tc_fill", Category: "shading", Samples: 393, Note: "Machine-code label `p4_tc_fill` inside 16-Slot L1d Tri-Cache + TBN (0.38% of total 20-core samples; 29.3% of kernel)."},
								{ID: "720p_p4_shade_5_l2", Name: "p4q_tri_go", Category: "shading", Samples: 74, Note: "Machine-code label `p4q_tri_go` inside 16-Slot L1d Tri-Cache + TBN (0.07% of total 20-core samples; 5.5% of kernel)."},
								{ID: "720p_p4_shade_5_other", Name: "other (5 labels)", Category: "shading", Samples: 122, Note: "Remaining 5 smaller labels inside 16-Slot L1d Tri-Cache + TBN."},
							},
						},
						{ID: "720p_p4_shade_6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 185, Note: "Wave 5 6-wide tree-reduced tile depth min/max scan (p4_zscan) feeding the 2.5D light bitmask.",
							Children: []flameNode{
								{ID: "720p_p4_shade_6_l0", Name: "p4_zscan", Category: "shading", Samples: 177, Note: "Machine-code label `p4_zscan` inside 2.5D Tile Z-Cull (0.17% of total 20-core samples; 95.7% of kernel)."},
								{ID: "720p_p4_shade_6_l1", Name: "p4_zcull_lp", Category: "shading", Samples: 7, Note: "Machine-code label `p4_zcull_lp` inside 2.5D Tile Z-Cull (0.01% of total 20-core samples; 3.8% of kernel)."},
								{ID: "720p_p4_shade_6_l2", Name: "p4_zcull_nx", Category: "shading", Samples: 1, Note: "Machine-code label `p4_zcull_nx` inside 2.5D Tile Z-Cull (0.00% of total 20-core samples; 0.5% of kernel)."},
							},
						},
					},
				},
				{ID: "720p_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 38448, Note: "4-Mode Heterogeneous DSU Dispatcher & batched ST_ITEMS_DONE barrier: intentionally parks 10x A725 cores during small <=128-tile passes at 720p (avoiding 220.1 ns C0<->C1 bounces), then lights up all 20 cores at 4K (cutting sync 2.62x to 14.09%).",
					Children: []flameNode{
						{ID: "720p_sync_bar_0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 34686, Note: "Wait-loop spin (wl_spin), batched ST_ITEMS_DONE (1 LDADDAL/thread/phase), and 4-mode heterogeneous DSU work-claiming.",
							Children: []flameNode{
								{ID: "720p_sync_bar_0_l0", Name: "wl_spin", Category: "sync", Samples: 33905, Note: "Machine-code label `wl_spin` inside Ticket Barrier & DSU Dispatch (32.50% of total 20-core samples; 97.7% of kernel)."},
								{ID: "720p_sync_bar_0_l1", Name: "dp_wait", Category: "sync", Samples: 419, Note: "Machine-code label `dp_wait` inside Ticket Barrier & DSU Dispatch (0.40% of total 20-core samples; 1.2% of kernel)."},
								{ID: "720p_sync_bar_0_l2", Name: "cwi_do_cas", Category: "sync", Samples: 186, Note: "Machine-code label `cwi_do_cas` inside Ticket Barrier & DSU Dispatch (0.18% of total 20-core samples; 0.5% of kernel)."},
								{ID: "720p_sync_bar_0_l3", Name: "cwi_retry", Category: "sync", Samples: 127, Note: "Machine-code label `cwi_retry` inside Ticket Barrier & DSU Dispatch (0.12% of total 20-core samples; 0.4% of kernel)."},
								{ID: "720p_sync_bar_0_l4", Name: "flush_items_done", Category: "sync", Samples: 13, Note: "Machine-code label `flush_items_done` inside Ticket Barrier & DSU Dispatch (0.01% of total 20-core samples; 0.0% of kernel)."},
								{ID: "720p_sync_bar_0_other", Name: "other (12 labels)", Category: "sync", Samples: 36, Note: "Remaining 12 smaller labels inside Ticket Barrier & DSU Dispatch."},
							},
						},
						{ID: "720p_sync_bar_1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 3762, Note: "Windows 11 ARM64 WaitOnAddress / WakeByAddressAll kernel sleep when A725 cores park during X925-only phases.",
							Children: []flameNode{
								{ID: "720p_sync_bar_1_l0", Name: "<win32_kernel_or_host>", Category: "sync", Samples: 3762, Note: "Machine-code label `<win32_kernel_or_host>` inside Win32 Futex / Syscall (3.61% of total 20-core samples; 100.0% of kernel)."},
							},
						},
					},
				},
				{ID: "720p_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10401, Note: "Super-fused post-FX stack: Bloom Stage 0 fused into Phase 5 (with whole-tile v15 dark-skip DC ZVA at 210.5 GB/s) + moving tiles of Phase 6, paired-Q GTAO, 4-texel vectorized Kawase upsample, and hoisted P7 Grade/CAS/AESE grain.",
					Children: []flameNode{
						{ID: "720p_p5_post_0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 4879, Note: "Final display pass with Wave 6 hoisted row pointers, 0xFF unoccluded GTAO fast skip, 4-load CAS, AESE+AESMC grain (38.6x vs Wang), and STNP Q stores.",
							Children: []flameNode{
								{ID: "720p_p5_post_0_l0", Name: "p7_grain_done", Category: "postfx", Samples: 2063, Note: "Machine-code label `p7_grain_done` inside P7 Grade + CAS + Grain (1.98% of total 20-core samples; 42.3% of kernel)."},
								{ID: "720p_p5_post_0_l1", Name: "p7_bloom_done", Category: "postfx", Samples: 1783, Note: "Machine-code label `p7_bloom_done` inside P7 Grade + CAS + Grain (1.71% of total 20-core samples; 36.5% of kernel)."},
								{ID: "720p_p5_post_0_l2", Name: "p7_ca_done", Category: "postfx", Samples: 606, Note: "Machine-code label `p7_ca_done` inside P7 Grade + CAS + Grain (0.58% of total 20-core samples; 12.4% of kernel)."},
								{ID: "720p_p5_post_0_other", Name: "other (14 labels)", Category: "postfx", Samples: 427, Note: "Remaining 14 smaller labels inside P7 Grade + CAS + Grain."},
							},
						},
						{ID: "720p_p5_post_1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 2182, Note: "Bit-exact 3-insn UHADD/URHADD TAA resolve super-fused with Bloom Stage 0 + whole-tile v15 dark-skip DC ZVA clear (210.5 GB/s).",
							Children: []flameNode{
								{ID: "720p_p5_post_1_l0", Name: "p5s_x", Category: "postfx", Samples: 1462, Note: "Machine-code label `p5s_x` inside P5 TAA + Fused Bloom0 (DC ZVA) (1.40% of total 20-core samples; 67.0% of kernel)."},
								{ID: "720p_p5_post_1_l1", Name: "p5_q_move", Category: "postfx", Samples: 286, Note: "Machine-code label `p5_q_move` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.27% of total 20-core samples; 13.1% of kernel)."},
								{ID: "720p_p5_post_1_l2", Name: "p5b_x", Category: "postfx", Samples: 119, Note: "Machine-code label `p5b_x` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.11% of total 20-core samples; 5.5% of kernel)."},
								{ID: "720p_p5_post_1_other", Name: "other (17 labels)", Category: "postfx", Samples: 315, Note: "Remaining 17 smaller labels inside P5 TAA + Fused Bloom0 (DC ZVA)."},
							},
						},
						{ID: "720p_p5_post_2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 1517, Note: "Wave 3 paired LDP Q horizon-based AO with 4-tile (128 B) cache-isolated cluster interleave eliminating OFF_GTAO_HALF false sharing.",
							Children: []flameNode{
								{ID: "720p_p5_post_2_l0", Name: "p9_tap", Category: "postfx", Samples: 1418, Note: "Machine-code label `p9_tap` inside P9 Tiled GTAO (1.36% of total 20-core samples; 93.5% of kernel)."},
								{ID: "720p_p5_post_2_l1", Name: "p9_x", Category: "postfx", Samples: 63, Note: "Machine-code label `p9_x` inside P9 Tiled GTAO (0.06% of total 20-core samples; 4.2% of kernel)."},
								{ID: "720p_p5_post_2_l2", Name: "p9_skip8", Category: "postfx", Samples: 27, Note: "Machine-code label `p9_skip8` inside P9 Tiled GTAO (0.03% of total 20-core samples; 1.8% of kernel)."},
								{ID: "720p_p5_post_2_other", Name: "other (4 labels)", Category: "postfx", Samples: 9, Note: "Remaining 4 smaller labels inside P9 Tiled GTAO."},
							},
						},
						{ID: "720p_p5_post_3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1066, Note: "Wave 5 4-output-texel vectorized Kawase upsample with zero-write skip (-30% 4K P10_b4) & RGBA16F downsample.",
							Children: []flameNode{
								{ID: "720p_p5_post_3_l0", Name: "p10_dn_x", Category: "postfx", Samples: 518, Note: "Machine-code label `p10_dn_x` inside P10 Kawase Bloom (0.50% of total 20-core samples; 48.6% of kernel)."},
								{ID: "720p_p5_post_3_l1", Name: "p10_up_x", Category: "postfx", Samples: 349, Note: "Machine-code label `p10_up_x` inside P10 Kawase Bloom (0.33% of total 20-core samples; 32.7% of kernel)."},
								{ID: "720p_p5_post_3_l2", Name: "p10_dn_1", Category: "postfx", Samples: 84, Note: "Machine-code label `p10_dn_1` inside P10 Kawase Bloom (0.08% of total 20-core samples; 7.9% of kernel)."},
								{ID: "720p_p5_post_3_other", Name: "other (10 labels)", Category: "postfx", Samples: 115, Note: "Remaining 10 smaller labels inside P10 Kawase Bloom."},
							},
						},
						{ID: "720p_p5_post_4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 757, Note: "180-deg velocity-guided motion blur super-fused with bloom0_one_tile for moving tiles so separate P10 Stage-0 barrier is eliminated.",
							Children: []flameNode{
								{ID: "720p_p5_post_4_l0", Name: "p6_x", Category: "postfx", Samples: 156, Note: "Machine-code label `p6_x` inside P6 Motion Blur + Fused Bloom0 (0.15% of total 20-core samples; 20.6% of kernel)."},
								{ID: "720p_p5_post_4_l1", Name: "p6_q_nz", Category: "postfx", Samples: 100, Note: "Machine-code label `p6_q_nz` inside P6 Motion Blur + Fused Bloom0 (0.10% of total 20-core samples; 13.2% of kernel)."},
								{ID: "720p_p5_post_4_l2", Name: "p6_q_div9", Category: "postfx", Samples: 82, Note: "Machine-code label `p6_q_div9` inside P6 Motion Blur + Fused Bloom0 (0.08% of total 20-core samples; 10.8% of kernel)."},
								{ID: "720p_p5_post_4_other", Name: "other (47 labels)", Category: "postfx", Samples: 419, Note: "Remaining 47 smaller labels inside P6 Motion Blur + Fused Bloom0."},
							},
						},
					},
				},
				{ID: "720p_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 4799, Note: "8-pixel (2x4) paired LDP/STP Q V-Buffer triangle rasterizer (p4_vx8) halving inner-loop branches and saturating X925's 4x 128-bit L1 load/store pipes.",
					Children: []flameNode{
						{ID: "720p_p4_rast_0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 4799, Note: "Wave 2 8-pixel paired LDP/STP Q V-Buffer rasterizer (p4_vx8) + fast L1d tile clear.",
							Children: []flameNode{
								{ID: "720p_p4_rast_0_l0", Name: "p4_vx8", Category: "raster", Samples: 4258, Note: "Machine-code label `p4_vx8` inside V-Buffer 2x4 Paired-Q Raster (4.08% of total 20-core samples; 88.7% of kernel)."},
								{ID: "720p_p4_rast_0_l1", Name: "p4_vx", Category: "raster", Samples: 433, Note: "Machine-code label `p4_vx` inside V-Buffer 2x4 Paired-Q Raster (0.42% of total 20-core samples; 9.0% of kernel)."},
								{ID: "720p_p4_rast_0_l2", Name: "p4_clr_l1", Category: "raster", Samples: 107, Note: "Machine-code label `p4_clr_l1` inside V-Buffer 2x4 Paired-Q Raster (0.10% of total 20-core samples; 2.2% of kernel)."},
								{ID: "720p_p4_rast_0_other", Name: "other (1 labels)", Category: "raster", Samples: 1, Note: "Remaining 1 smaller labels inside V-Buffer 2x4 Paired-Q Raster."},
							},
						},
					},
				},
				{ID: "720p_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 2380, Note: "Pinned exclusively to Cluster 1's 5x Cortex-X925 (16 MiB L3) so vertex transform, skeletal skinning, 64x64 tile binning, and 64-band shadow raster never pay the 220.1 ns C0<->C1 fabric hop.",
					Children: []flameNode{
						{ID: "720p_p13_geom_0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1105, Note: "5-core C1 X925 (16 MiB L3) 64x64 tile binning with zero cross-cluster atomic contention.",
							Children: []flameNode{
								{ID: "720p_p13_geom_0_l0", Name: "p2_cam_setup", Category: "geom", Samples: 172, Note: "Machine-code label `p2_cam_setup` inside P2 64x64 Tile Binning (0.16% of total 20-core samples; 15.6% of kernel)."},
								{ID: "720p_p13_geom_0_l1", Name: "p2_sh_vtx", Category: "geom", Samples: 150, Note: "Machine-code label `p2_sh_vtx` inside P2 64x64 Tile Binning (0.14% of total 20-core samples; 13.6% of kernel)."},
								{ID: "720p_p13_geom_0_l2", Name: "p2_lp", Category: "geom", Samples: 136, Note: "Machine-code label `p2_lp` inside P2 64x64 Tile Binning (0.13% of total 20-core samples; 12.3% of kernel)."},
								{ID: "720p_p13_geom_0_other", Name: "other (28 labels)", Category: "geom", Samples: 647, Note: "Remaining 28 smaller labels inside P2 64x64 Tile Binning."},
							},
						},
						{ID: "720p_p13_geom_1", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 670, Note: "5-core C1 X925 (16 MiB L3) 64-band shadow depth rasterization.",
							Children: []flameNode{
								{ID: "720p_p13_geom_1_l0", Name: "p3_cb_lp", Category: "geom", Samples: 380, Note: "Machine-code label `p3_cb_lp` inside P3 64-Band Shadow Map (0.36% of total 20-core samples; 56.7% of kernel)."},
								{ID: "720p_p13_geom_1_l1", Name: "p3_tri", Category: "geom", Samples: 181, Note: "Machine-code label `p3_tri` inside P3 64-Band Shadow Map (0.17% of total 20-core samples; 27.0% of kernel)."},
								{ID: "720p_p13_geom_1_l2", Name: "p3_rx", Category: "geom", Samples: 106, Note: "Machine-code label `p3_rx` inside P3 64-Band Shadow Map (0.10% of total 20-core samples; 15.8% of kernel)."},
								{ID: "720p_p13_geom_1_other", Name: "other (2 labels)", Category: "geom", Samples: 3, Note: "Remaining 2 smaller labels inside P3 64-Band Shadow Map."},
							},
						},
						{ID: "720p_p13_geom_2", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 601, Note: "5-core C1 X925 (16 MiB L3) vertex transform, fused 4-wide NEON skeletal skinning, and 3D near-plane clipping.",
							Children: []flameNode{
								{ID: "720p_p13_geom_2_l0", Name: "p1_fps_vtx", Category: "geom", Samples: 143, Note: "Machine-code label `p1_fps_vtx` inside P1 Vertex + Skin + Clip (0.14% of total 20-core samples; 23.8% of kernel)."},
								{ID: "720p_p13_geom_2_l1", Name: "skf_norm", Category: "geom", Samples: 105, Note: "Machine-code label `skf_norm` inside P1 Vertex + Skin + Clip (0.10% of total 20-core samples; 17.5% of kernel)."},
								{ID: "720p_p13_geom_2_l2", Name: "p1_fvm_prj", Category: "geom", Samples: 64, Note: "Machine-code label `p1_fvm_prj` inside P1 Vertex + Skin + Clip (0.06% of total 20-core samples; 10.6% of kernel)."},
								{ID: "720p_p13_geom_2_other", Name: "other (21 labels)", Category: "geom", Samples: 289, Note: "Remaining 21 smaller labels inside P1 Vertex + Skin + Clip."},
							},
						},
						{ID: "720p_p13_geom_3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 4, Note: "Per-frame setup, Jolt NEON rigid-body physics, 24-register Lua JIT, and HUD overlay (<0.01% of total silicon time).",
							Children: []flameNode{
								{ID: "720p_p13_geom_3_l0", Name: "rf_swap_a", Category: "geom", Samples: 1, Note: "Machine-code label `rf_swap_a` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 25.0% of kernel)."},
								{ID: "720p_p13_geom_3_l1", Name: "rf_post_done", Category: "geom", Samples: 1, Note: "Machine-code label `rf_post_done` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 25.0% of kernel)."},
								{ID: "720p_p13_geom_3_l2", Name: "phase4_tiles", Category: "geom", Samples: 1, Note: "Machine-code label `phase4_tiles` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 25.0% of kernel)."},
								{ID: "720p_p13_geom_3_other", Name: "other (1 labels)", Category: "geom", Samples: 1, Note: "Remaining 1 smaller labels inside P0 Setup / Physics / HUD."},
							},
						},
					},
				},
			},
		},
		ByCluster: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon by DSU Cluster (720p Ultra · 319 FPS · 3.13 ms)", Category: "root", Samples: 104320,
			Note: "Cluster-sharded breakdown exposing our 4-Mode Heterogeneous DSU Scheduler across C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "720p_c1_x925", Name: "Cluster 1 · 5× Cortex-X925 (16 MiB L3)", Category: "cluster1", Samples: 26080, Note: "Primary 5-core Cortex-X925 cluster (16 MiB L3): handles 100% of 5-core P1–P3 geometry/binning/shadow, 10-core Post-FX at 720p, and all-20-core P4 TBDR shading & 4K Post-FX.",
					Children: []flameNode{
						{ID: "720p_c1_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 12398, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Shading (TBDR): 47.5% of cluster time (11.88% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 7258, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 27.8% of this cluster's time (6.96% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1959, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 8W FP16 ACES + Pack: 7.5% of this cluster's time (1.88% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1362, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.2% of this cluster's time (1.31% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 721, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 2.8% of this cluster's time (0.69% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 710, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 2.7% of this cluster's time (0.68% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 346, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.3% of this cluster's time (0.33% of 20-core total)."},
								{ID: "720p_c1_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 42, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.04% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 5695, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P5–P10 · Post-FX: 21.8% of cluster time (5.46% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 2422, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P7 Grade + CAS + Grain: 9.3% of this cluster's time (2.32% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 1062, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 4.1% of this cluster's time (1.02% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k2", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1058, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P10 Kawase Bloom: 4.1% of this cluster's time (1.01% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k3", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 773, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P9 Tiled GTAO: 3.0% of this cluster's time (0.74% of 20-core total)."},
								{ID: "720p_c1_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 380, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.5% of this cluster's time (0.36% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 4493, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> Sync / Barrier & Idle: 17.2% of cluster time (4.31% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 3373, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 12.9% of this cluster's time (3.23% of 20-core total)."},
								{ID: "720p_c1_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1120, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Win32 Futex / Syscall: 4.3% of this cluster's time (1.07% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 2373, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P1–P3 · Geom & Shadow: 9.1% of cluster time (2.27% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1104, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P2 64x64 Tile Binning: 4.2% of this cluster's time (1.06% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k1", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 670, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P3 64-Band Shadow Map: 2.6% of this cluster's time (0.64% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k2", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 596, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P1 Vertex + Skin + Clip: 2.3% of this cluster's time (0.57% of 20-core total)."},
								{ID: "720p_c1_x925_p13_geom_k3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 3, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "720p_c1_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1121, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Raster (V-Buffer): 4.3% of cluster time (1.07% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1121, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.3% of this cluster's time (1.07% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c0_x925", Name: "Cluster 0 · 5× Cortex-X925 (8 MiB L3)", Category: "cluster2", Samples: 26080, Note: "Secondary 5-core Cortex-X925 cluster (8 MiB L3): joins P4 TBDR shading and 10-core Post-FX, skipping C1-local P1–P3 to avoid 220.1 ns cross-cluster L3 bounces.",
					Children: []flameNode{
						{ID: "720p_c0_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 12293, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Shading (TBDR): 47.1% of cluster time (11.78% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 7145, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 27.4% of this cluster's time (6.85% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1890, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 8W FP16 ACES + Pack: 7.2% of this cluster's time (1.81% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1248, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 4.8% of this cluster's time (1.20% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 882, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 3.4% of this cluster's time (0.85% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 755, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 2.9% of this cluster's time (0.72% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 342, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.3% of this cluster's time (0.33% of 20-core total)."},
								{ID: "720p_c0_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 31, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 2.5D Tile Z-Cull: 0.1% of this cluster's time (0.03% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 7918, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> Sync / Barrier & Idle: 30.4% of cluster time (7.59% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 6760, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 25.9% of this cluster's time (6.48% of 20-core total)."},
								{ID: "720p_c0_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1158, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Win32 Futex / Syscall: 4.4% of this cluster's time (1.11% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 4695, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P5–P10 · Post-FX: 18.0% of cluster time (4.50% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 2454, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P7 Grade + CAS + Grain: 9.4% of this cluster's time (2.35% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 1116, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 4.3% of this cluster's time (1.07% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 744, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P9 Tiled GTAO: 2.9% of this cluster's time (0.71% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k3", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 376, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.4% of this cluster's time (0.36% of 20-core total)."},
								{ID: "720p_c0_x925_p5_post_k4", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 5, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1173, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Raster (V-Buffer): 4.5% of cluster time (1.12% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1173, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.5% of this cluster's time (1.12% of 20-core total)."},
							},
						},
						{ID: "720p_c0_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_x925_p13_geom_k0", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c1_a725", Name: "Cluster 1 · 5× Cortex-A725 (16 MiB L3)", Category: "cluster0", Samples: 26080, Note: "Efficiency 5-core Cortex-A725 cluster sharing C1's 16 MiB L3: joins heavy P4 TBDR shading (and 4K Post-FX), yields small <=128-tile passes to X925, and bows out on the last 8 items via Anti-A725-Tail Guard.",
					Children: []flameNode{
						{ID: "720p_c1_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 13428, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> Sync / Barrier & Idle: 51.5% of cluster time (12.87% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 12603, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 48.3% of this cluster's time (12.08% of 20-core total)."},
								{ID: "720p_c1_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 825, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Win32 Futex / Syscall: 3.2% of this cluster's time (0.79% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 11365, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Shading (TBDR): 43.6% of cluster time (10.89% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 5918, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 22.7% of this cluster's time (5.67% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 1902, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 7.3% of this cluster's time (1.82% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k2", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1562, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 8W FP16 ACES + Pack: 6.0% of this cluster's time (1.50% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k3", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 867, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.3% of this cluster's time (0.83% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k4", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 778, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.0% of this cluster's time (0.75% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 288, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.1% of this cluster's time (0.28% of 20-core total)."},
								{ID: "720p_c1_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 50, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.05% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1284, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Raster (V-Buffer): 4.9% of cluster time (1.23% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1284, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.9% of this cluster's time (1.23% of 20-core total)."},
							},
						},
						{ID: "720p_c1_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 3, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P5–P10 · Post-FX: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c1_a725_p5_post_k0", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c1_a725_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c1_a725_p5_post_k2", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P7 Grade + CAS + Grain: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "720p_c0_a725", Name: "Cluster 0 · 5× Cortex-A725 (8 MiB L3)", Category: "cluster0", Samples: 26080, Note: "Efficiency 5-core Cortex-A725 cluster sharing C0's 8 MiB L3: joins all-20-core P4 TBDR shading & 4K Post-FX with 4-tile (128 B) cache-isolated interleave eliminating OFF_GTAO_HALF false sharing.",
					Children: []flameNode{
						{ID: "720p_c0_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 12609, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> Sync / Barrier & Idle: 48.3% of cluster time (12.09% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 11950, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 45.8% of this cluster's time (11.46% of 20-core total)."},
								{ID: "720p_c0_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 659, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Win32 Futex / Syscall: 2.5% of this cluster's time (0.63% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 12236, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Shading (TBDR): 46.9% of cluster time (11.73% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 6408, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 24.6% of this cluster's time (6.14% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 1920, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 7.4% of this cluster's time (1.84% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k2", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 1618, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 8W FP16 ACES + Pack: 6.2% of this cluster's time (1.55% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 933, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.6% of this cluster's time (0.89% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 929, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.6% of this cluster's time (0.89% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 366, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 1.4% of this cluster's time (0.35% of 20-core total)."},
								{ID: "720p_c0_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 62, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.06% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 1221, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Raster (V-Buffer): 4.7% of cluster time (1.17% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 1221, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 4.7% of this cluster's time (1.17% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 8, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P5–P10 · Post-FX: 0.0% of cluster time (0.01% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p5_post_k0", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p5_post_k1", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p5_post_k2", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P7 Grade + CAS + Grain: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p5_post_k3", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "720p_c0_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 6, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.01% of all 20 cores).",
							Children: []flameNode{
								{ID: "720p_c0_a725_p13_geom_k0", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 5, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "720p_c0_a725_p13_geom_k1", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
			},
		},
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 1, Values: []float64{2.41, 2.36, 2.35, 2.37, 2.39, 2.32, 2.35, 2.36, 2.37, 2.38, 2.16, 2.16, 2.18, 2.18, 2.21, 2.37, 2.34, 2.35, 2.33, 2.34}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 2, Values: []float64{1.15, 1.00, 1.10, 1.09, 1.12, 0.88, 0.92, 0.91, 0.90, 0.88, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 3, Values: []float64{0.20, 0.24, 0.21, 0.22, 0.20, 0.22, 0.23, 0.21, 0.23, 0.24, 0.26, 0.26, 0.24, 0.24, 0.23, 0.24, 0.25, 0.22, 0.22, 0.24}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 4, Values: []float64{0.49, 0.44, 0.45, 0.44, 0.45, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "sync", Name: kit.Lit("Sync / Barrier & Idle"), Slot: 5, Values: []float64{0.75, 0.96, 0.88, 0.89, 0.83, 1.57, 1.50, 1.52, 1.49, 1.50, 2.59, 2.58, 2.58, 2.57, 2.56, 2.39, 2.41, 2.43, 2.45, 2.42}},
		},
	},
	"4k": {
		Key: "4k", Label: "4K UHD Ultra · 57 FPS · 17.52 ms", Summary: "3840x2160 --fx-ultra -j 20 · 203,080 steady-state 20-core AArch64 PC samples",
		Total: 203080, FrameMS: 17.52, FPS: 57,
		Merged: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon (10x X925 + 10x A725 · 4K UHD Ultra · 57 FPS · 17.52 ms)", Category: "root", Samples: 203080,
			Note: "Steady-state 20-core AArch64 PC profile (3840x2160 --fx-ultra -j 20 · 203,080 steady-state AArch64 PC samples across all 20 pinned threads) across 4 pinned clusters: C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "4k_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 109618, Note: "64x64 L1d-resident TBDR tile shading on N1X: 6-pipe Cortex-X925 NEON/SVE2 LD1W/LD1B hardware gathers (3.02x), FRECPE/FRSQRTE+1-NR replacing 0.25/c FDIV/FSQRT, dual-light 6-wide lockstep, Same-Texel Single-Load 4x4 PCF fast path, and 8W FP16 ACES.",
					Children: []flameNode{
						{ID: "4k_p4_shade_0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 57270, Note: "Core 4-wide NEON SoA material evaluation using SVE2 PTRUE + LD1W/LD1B hardware gathers across all texture & mip sites (3.02x vs scalar UMOV+LDR+INS) and FRECPE/FRSQRTE+1-NR.",
							Children: []flameNode{
								{ID: "4k_p4_shade_0_l0", Name: "p4q_2k_pt", Category: "shading", Samples: 9247, Note: "Machine-code label `p4q_2k_pt` inside 4-Wide SoA PBR + SVE2 Gather (4.55% of total 20-core samples; 16.1% of kernel)."},
								{ID: "4k_p4_shade_0_l1", Name: "p4q_nobump", Category: "shading", Samples: 8881, Note: "Machine-code label `p4q_nobump` inside 4-Wide SoA PBR + SVE2 Gather (4.37% of total 20-core samples; 15.5% of kernel)."},
								{ID: "4k_p4_shade_0_l2", Name: "p4q_ndotl_clamp", Category: "shading", Samples: 3289, Note: "Machine-code label `p4q_ndotl_clamp` inside 4-Wide SoA PBR + SVE2 Gather (1.62% of total 20-core samples; 5.7% of kernel)."},
								{ID: "4k_p4_shade_0_l3", Name: "p4q_tx_done", Category: "shading", Samples: 2459, Note: "Machine-code label `p4q_tx_done` inside 4-Wide SoA PBR + SVE2 Gather (1.21% of total 20-core samples; 4.3% of kernel)."},
								{ID: "4k_p4_shade_0_l4", Name: "p4q_ggx", Category: "shading", Samples: 2309, Note: "Machine-code label `p4q_ggx` inside 4-Wide SoA PBR + SVE2 Gather (1.14% of total 20-core samples; 4.0% of kernel)."},
								{ID: "4k_p4_shade_0_other", Name: "other (58 labels)", Category: "shading", Samples: 31085, Note: "Remaining 58 smaller labels inside 4-Wide SoA PBR + SVE2 Gather."},
							},
						},
						{ID: "4k_p4_shade_1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 20059, Note: "8-wide IEEE FP16 (.8H) ACES filmic tonemapping and sRGB pack exploiting X925's 6-pipe 48 FP16 FMA/c array.",
							Children: []flameNode{
								{ID: "4k_p4_shade_1_l0", Name: "p4q8_aces", Category: "shading", Samples: 15072, Note: "Machine-code label `p4q8_aces` inside 8W FP16 ACES + Pack (7.42% of total 20-core samples; 75.1% of kernel)."},
								{ID: "4k_p4_shade_1_l1", Name: "p4q_aces", Category: "shading", Samples: 4873, Note: "Machine-code label `p4q_aces` inside 8W FP16 ACES + Pack (2.40% of total 20-core samples; 24.3% of kernel)."},
								{ID: "4k_p4_shade_1_l2", Name: "aces_srgb_pack_neon", Category: "shading", Samples: 114, Note: "Machine-code label `aces_srgb_pack_neon` inside 8W FP16 ACES + Pack (0.06% of total 20-core samples; 0.6% of kernel)."},
							},
						},
						{ID: "4k_p4_shade_2", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 14160, Note: "Wave 5 dual-light 6-wide lockstep (w5 == 15) + 2.5D Z-band culled lighting loop filling all 6 X925 FP32 FMLA pipes simultaneously.",
							Children: []flameNode{
								{ID: "4k_p4_shade_2_l0", Name: "p4q_dl_nospot", Category: "shading", Samples: 7109, Note: "Machine-code label `p4q_dl_nospot` inside Tiled Lights (Dual-Light 6W) (3.50% of total 20-core samples; 50.2% of kernel)."},
								{ID: "4k_p4_shade_2_l1", Name: "p4q_dl_grp", Category: "shading", Samples: 3375, Note: "Machine-code label `p4q_dl_grp` inside Tiled Lights (Dual-Light 6W) (1.66% of total 20-core samples; 23.8% of kernel)."},
								{ID: "4k_p4_shade_2_l2", Name: "p4q_dl_gnext", Category: "shading", Samples: 2301, Note: "Machine-code label `p4q_dl_gnext` inside Tiled Lights (Dual-Light 6W) (1.13% of total 20-core samples; 16.2% of kernel)."},
								{ID: "4k_p4_shade_2_l3", Name: "p4q_lights", Category: "shading", Samples: 567, Note: "Machine-code label `p4q_lights` inside Tiled Lights (Dual-Light 6W) (0.28% of total 20-core samples; 4.0% of kernel)."},
								{ID: "4k_p4_shade_2_l4", Name: "p4q_dl_l1", Category: "shading", Samples: 367, Note: "Machine-code label `p4q_dl_l1` inside Tiled Lights (Dual-Light 6W) (0.18% of total 20-core samples; 2.6% of kernel)."},
								{ID: "4k_p4_shade_2_other", Name: "other (3 labels)", Category: "shading", Samples: 441, Note: "Remaining 3 smaller labels inside Tiled Lights (Dual-Light 6W)."},
							},
						},
						{ID: "4k_p4_shade_3", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 8662, Note: "Wave 2 SVE2 LD1B direct SoA octahedral HDRI lookup eliminating 4-lane VTRN transpose overhead.",
							Children: []flameNode{
								{ID: "4k_p4_shade_3_l0", Name: "p4q_hdri", Category: "shading", Samples: 8590, Note: "Machine-code label `p4q_hdri` inside IBL / Octant HDRI (SVE2 SoA) (4.23% of total 20-core samples; 99.2% of kernel)."},
								{ID: "4k_p4_shade_3_l1", Name: "bg_x", Category: "shading", Samples: 44, Note: "Machine-code label `bg_x` inside IBL / Octant HDRI (SVE2 SoA) (0.02% of total 20-core samples; 0.5% of kernel)."},
								{ID: "4k_p4_shade_3_l2", Name: "eh_fps_strips", Category: "shading", Samples: 22, Note: "Machine-code label `eh_fps_strips` inside IBL / Octant HDRI (SVE2 SoA) (0.01% of total 20-core samples; 0.3% of kernel)."},
								{ID: "4k_p4_shade_3_other", Name: "other (1 labels)", Category: "shading", Samples: 6, Note: "Remaining 1 smaller labels inside IBL / Octant HDRI (SVE2 SoA)."},
							},
						},
						{ID: "4k_p4_shade_4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 7530, Note: "Wave 4 Same-Texel Single-Load 4x4 PCF fast path (all-lit/all-shadowed box reject in 18 insns + Wave 8b single-FMOV check) slashing sample_shadow_pcf to <1.6%.",
							Children: []flameNode{
								{ID: "4k_p4_shade_4_l0", Name: "p4q_do_pcf", Category: "shading", Samples: 2923, Note: "Machine-code label `p4q_do_pcf` inside Shadows (Same-Texel + 4x4 PCF) (1.44% of total 20-core samples; 38.8% of kernel)."},
								{ID: "4k_p4_shade_4_l1", Name: "p4q_shadow", Category: "shading", Samples: 2691, Note: "Machine-code label `p4q_shadow` inside Shadows (Same-Texel + 4x4 PCF) (1.33% of total 20-core samples; 35.7% of kernel)."},
								{ID: "4k_p4_shade_4_l2", Name: "sample_shadow_pcf", Category: "shading", Samples: 1916, Note: "Machine-code label `sample_shadow_pcf` inside Shadows (Same-Texel + 4x4 PCF) (0.94% of total 20-core samples; 25.4% of kernel)."},
							},
						},
						{ID: "4k_p4_shade_5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 1482, Note: "16-slot direct-mapped L1d triangle plane-equation cache + Wave 5 p4q_tri8 fast entry and fast_rcp fill.",
							Children: []flameNode{
								{ID: "4k_p4_shade_5_l0", Name: "p4_oid_st", Category: "shading", Samples: 656, Note: "Machine-code label `p4_oid_st` inside 16-Slot L1d Tri-Cache + TBN (0.32% of total 20-core samples; 44.3% of kernel)."},
								{ID: "4k_p4_shade_5_l1", Name: "p4_tc_fill", Category: "shading", Samples: 374, Note: "Machine-code label `p4_tc_fill` inside 16-Slot L1d Tri-Cache + TBN (0.18% of total 20-core samples; 25.2% of kernel)."},
								{ID: "4k_p4_shade_5_l2", Name: "p4q_tri_go", Category: "shading", Samples: 138, Note: "Machine-code label `p4q_tri_go` inside 16-Slot L1d Tri-Cache + TBN (0.07% of total 20-core samples; 9.3% of kernel)."},
								{ID: "4k_p4_shade_5_other", Name: "other (5 labels)", Category: "shading", Samples: 314, Note: "Remaining 5 smaller labels inside 16-Slot L1d Tri-Cache + TBN."},
							},
						},
						{ID: "4k_p4_shade_6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 455, Note: "Wave 5 6-wide tree-reduced tile depth min/max scan (p4_zscan) feeding the 2.5D light bitmask.",
							Children: []flameNode{
								{ID: "4k_p4_shade_6_l0", Name: "p4_zscan", Category: "shading", Samples: 439, Note: "Machine-code label `p4_zscan` inside 2.5D Tile Z-Cull (0.22% of total 20-core samples; 96.5% of kernel)."},
								{ID: "4k_p4_shade_6_l1", Name: "p4_zcull_lp", Category: "shading", Samples: 16, Note: "Machine-code label `p4_zcull_lp` inside 2.5D Tile Z-Cull (0.01% of total 20-core samples; 3.5% of kernel)."},
							},
						},
					},
				},
				{ID: "4k_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 49564, Note: "Super-fused post-FX stack: Bloom Stage 0 fused into Phase 5 (with whole-tile v15 dark-skip DC ZVA at 210.5 GB/s) + moving tiles of Phase 6, paired-Q GTAO, 4-texel vectorized Kawase upsample, and hoisted P7 Grade/CAS/AESE grain.",
					Children: []flameNode{
						{ID: "4k_p5_post_0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 21924, Note: "Final display pass with Wave 6 hoisted row pointers, 0xFF unoccluded GTAO fast skip, 4-load CAS, AESE+AESMC grain (38.6x vs Wang), and STNP Q stores.",
							Children: []flameNode{
								{ID: "4k_p5_post_0_l0", Name: "p7_grain_done", Category: "postfx", Samples: 7743, Note: "Machine-code label `p7_grain_done` inside P7 Grade + CAS + Grain (3.81% of total 20-core samples; 35.3% of kernel)."},
								{ID: "4k_p5_post_0_l1", Name: "p7_bloom_done", Category: "postfx", Samples: 5929, Note: "Machine-code label `p7_bloom_done` inside P7 Grade + CAS + Grain (2.92% of total 20-core samples; 27.0% of kernel)."},
								{ID: "4k_p5_post_0_l2", Name: "p7_ca_done", Category: "postfx", Samples: 5635, Note: "Machine-code label `p7_ca_done` inside P7 Grade + CAS + Grain (2.77% of total 20-core samples; 25.7% of kernel)."},
								{ID: "4k_p5_post_0_l3", Name: "p7_do_grade", Category: "postfx", Samples: 681, Note: "Machine-code label `p7_do_grade` inside P7 Grade + CAS + Grain (0.34% of total 20-core samples; 3.1% of kernel)."},
								{ID: "4k_p5_post_0_l4", Name: "p7_gtao_done", Category: "postfx", Samples: 524, Note: "Machine-code label `p7_gtao_done` inside P7 Grade + CAS + Grain (0.26% of total 20-core samples; 2.4% of kernel)."},
								{ID: "4k_p5_post_0_other", Name: "other (14 labels)", Category: "postfx", Samples: 1412, Note: "Remaining 14 smaller labels inside P7 Grade + CAS + Grain."},
							},
						},
						{ID: "4k_p5_post_1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 13116, Note: "Bit-exact 3-insn UHADD/URHADD TAA resolve super-fused with Bloom Stage 0 + whole-tile v15 dark-skip DC ZVA clear (210.5 GB/s).",
							Children: []flameNode{
								{ID: "4k_p5_post_1_l0", Name: "p5s_x", Category: "postfx", Samples: 8352, Note: "Machine-code label `p5s_x` inside P5 TAA + Fused Bloom0 (DC ZVA) (4.11% of total 20-core samples; 63.7% of kernel)."},
								{ID: "4k_p5_post_1_l1", Name: "p5_q_move", Category: "postfx", Samples: 1362, Note: "Machine-code label `p5_q_move` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.67% of total 20-core samples; 10.4% of kernel)."},
								{ID: "4k_p5_post_1_l2", Name: "p5_cp_32", Category: "postfx", Samples: 607, Note: "Machine-code label `p5_cp_32` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.30% of total 20-core samples; 4.6% of kernel)."},
								{ID: "4k_p5_post_1_l3", Name: "p5s_nx", Category: "postfx", Samples: 607, Note: "Machine-code label `p5s_nx` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.30% of total 20-core samples; 4.6% of kernel)."},
								{ID: "4k_p5_post_1_l4", Name: "p5_b0_zva", Category: "postfx", Samples: 367, Note: "Machine-code label `p5_b0_zva` inside P5 TAA + Fused Bloom0 (DC ZVA) (0.18% of total 20-core samples; 2.8% of kernel)."},
								{ID: "4k_p5_post_1_other", Name: "other (23 labels)", Category: "postfx", Samples: 1821, Note: "Remaining 23 smaller labels inside P5 TAA + Fused Bloom0 (DC ZVA)."},
							},
						},
						{ID: "4k_p5_post_2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 9476, Note: "Wave 3 paired LDP Q horizon-based AO with 4-tile (128 B) cache-isolated cluster interleave eliminating OFF_GTAO_HALF false sharing.",
							Children: []flameNode{
								{ID: "4k_p5_post_2_l0", Name: "p9_tap", Category: "postfx", Samples: 8608, Note: "Machine-code label `p9_tap` inside P9 Tiled GTAO (4.24% of total 20-core samples; 90.8% of kernel)."},
								{ID: "4k_p5_post_2_l1", Name: "p9_skip8", Category: "postfx", Samples: 451, Note: "Machine-code label `p9_skip8` inside P9 Tiled GTAO (0.22% of total 20-core samples; 4.8% of kernel)."},
								{ID: "4k_p5_post_2_l2", Name: "p9_x", Category: "postfx", Samples: 377, Note: "Machine-code label `p9_x` inside P9 Tiled GTAO (0.19% of total 20-core samples; 4.0% of kernel)."},
								{ID: "4k_p5_post_2_other", Name: "other (4 labels)", Category: "postfx", Samples: 40, Note: "Remaining 4 smaller labels inside P9 Tiled GTAO."},
							},
						},
						{ID: "4k_p5_post_3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 3501, Note: "Wave 5 4-output-texel vectorized Kawase upsample with zero-write skip (-30% 4K P10_b4) & RGBA16F downsample.",
							Children: []flameNode{
								{ID: "4k_p5_post_3_l0", Name: "p10_up_x", Category: "postfx", Samples: 1597, Note: "Machine-code label `p10_up_x` inside P10 Kawase Bloom (0.79% of total 20-core samples; 45.6% of kernel)."},
								{ID: "4k_p5_post_3_l1", Name: "p10_dn_x", Category: "postfx", Samples: 1483, Note: "Machine-code label `p10_dn_x` inside P10 Kawase Bloom (0.73% of total 20-core samples; 42.4% of kernel)."},
								{ID: "4k_p5_post_3_l2", Name: "p10_dn_1", Category: "postfx", Samples: 147, Note: "Machine-code label `p10_dn_1` inside P10 Kawase Bloom (0.07% of total 20-core samples; 4.2% of kernel)."},
								{ID: "4k_p5_post_3_other", Name: "other (12 labels)", Category: "postfx", Samples: 274, Note: "Remaining 12 smaller labels inside P10 Kawase Bloom."},
							},
						},
						{ID: "4k_p5_post_4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 1547, Note: "180-deg velocity-guided motion blur super-fused with bloom0_one_tile for moving tiles so separate P10 Stage-0 barrier is eliminated.",
							Children: []flameNode{
								{ID: "4k_p5_post_4_l0", Name: "p6_q_nz", Category: "postfx", Samples: 265, Note: "Machine-code label `p6_q_nz` inside P6 Motion Blur + Fused Bloom0 (0.13% of total 20-core samples; 17.1% of kernel)."},
								{ID: "4k_p5_post_4_l1", Name: "p6_q_div9", Category: "postfx", Samples: 224, Note: "Machine-code label `p6_q_div9` inside P6 Motion Blur + Fused Bloom0 (0.11% of total 20-core samples; 14.5% of kernel)."},
								{ID: "4k_p5_post_4_l2", Name: "p6_x", Category: "postfx", Samples: 212, Note: "Machine-code label `p6_x` inside P6 Motion Blur + Fused Bloom0 (0.10% of total 20-core samples; 13.7% of kernel)."},
								{ID: "4k_p5_post_4_other", Name: "other (44 labels)", Category: "postfx", Samples: 846, Note: "Remaining 44 smaller labels inside P6 Motion Blur + Fused Bloom0."},
							},
						},
					},
				},
				{ID: "4k_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 28616, Note: "4-Mode Heterogeneous DSU Dispatcher & batched ST_ITEMS_DONE barrier: intentionally parks 10x A725 cores during small <=128-tile passes at 720p (avoiding 220.1 ns C0<->C1 bounces), then lights up all 20 cores at 4K (cutting sync 2.62x to 14.09%).",
					Children: []flameNode{
						{ID: "4k_sync_bar_0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 20955, Note: "Wait-loop spin (wl_spin), batched ST_ITEMS_DONE (1 LDADDAL/thread/phase), and 4-mode heterogeneous DSU work-claiming.",
							Children: []flameNode{
								{ID: "4k_sync_bar_0_l0", Name: "wl_spin", Category: "sync", Samples: 19779, Note: "Machine-code label `wl_spin` inside Ticket Barrier & DSU Dispatch (9.74% of total 20-core samples; 94.4% of kernel)."},
								{ID: "4k_sync_bar_0_l1", Name: "cwi_do_cas", Category: "sync", Samples: 450, Note: "Machine-code label `cwi_do_cas` inside Ticket Barrier & DSU Dispatch (0.22% of total 20-core samples; 2.1% of kernel)."},
								{ID: "4k_sync_bar_0_l2", Name: "dp_wait", Category: "sync", Samples: 308, Note: "Machine-code label `dp_wait` inside Ticket Barrier & DSU Dispatch (0.15% of total 20-core samples; 1.5% of kernel)."},
								{ID: "4k_sync_bar_0_l3", Name: "cwi_retry", Category: "sync", Samples: 220, Note: "Machine-code label `cwi_retry` inside Ticket Barrier & DSU Dispatch (0.11% of total 20-core samples; 1.0% of kernel)."},
								{ID: "4k_sync_bar_0_l4", Name: "clm_ok_5", Category: "sync", Samples: 108, Note: "Machine-code label `clm_ok_5` inside Ticket Barrier & DSU Dispatch (0.05% of total 20-core samples; 0.5% of kernel)."},
								{ID: "4k_sync_bar_0_other", Name: "other (12 labels)", Category: "sync", Samples: 90, Note: "Remaining 12 smaller labels inside Ticket Barrier & DSU Dispatch."},
							},
						},
						{ID: "4k_sync_bar_1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 7661, Note: "Windows 11 ARM64 WaitOnAddress / WakeByAddressAll kernel sleep when A725 cores park during X925-only phases.",
							Children: []flameNode{
								{ID: "4k_sync_bar_1_l0", Name: "<win32_kernel_or_host>", Category: "sync", Samples: 7661, Note: "Machine-code label `<win32_kernel_or_host>` inside Win32 Futex / Syscall (3.77% of total 20-core samples; 100.0% of kernel)."},
							},
						},
					},
				},
				{ID: "4k_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 13821, Note: "8-pixel (2x4) paired LDP/STP Q V-Buffer triangle rasterizer (p4_vx8) halving inner-loop branches and saturating X925's 4x 128-bit L1 load/store pipes.",
					Children: []flameNode{
						{ID: "4k_p4_rast_0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 13821, Note: "Wave 2 8-pixel paired LDP/STP Q V-Buffer rasterizer (p4_vx8) + fast L1d tile clear.",
							Children: []flameNode{
								{ID: "4k_p4_rast_0_l0", Name: "p4_vx8", Category: "raster", Samples: 13121, Note: "Machine-code label `p4_vx8` inside V-Buffer 2x4 Paired-Q Raster (6.46% of total 20-core samples; 94.9% of kernel)."},
								{ID: "4k_p4_rast_0_l1", Name: "p4_vx", Category: "raster", Samples: 438, Note: "Machine-code label `p4_vx` inside V-Buffer 2x4 Paired-Q Raster (0.22% of total 20-core samples; 3.2% of kernel)."},
								{ID: "4k_p4_rast_0_l2", Name: "p4_clr_l1", Category: "raster", Samples: 261, Note: "Machine-code label `p4_clr_l1` inside V-Buffer 2x4 Paired-Q Raster (0.13% of total 20-core samples; 1.9% of kernel)."},
								{ID: "4k_p4_rast_0_l3", Name: "p4_tile_done", Category: "raster", Samples: 1, Note: "Machine-code label `p4_tile_done` inside V-Buffer 2x4 Paired-Q Raster (0.00% of total 20-core samples; 0.0% of kernel)."},
							},
						},
					},
				},
				{ID: "4k_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 1461, Note: "Pinned exclusively to Cluster 1's 5x Cortex-X925 (16 MiB L3) so vertex transform, skeletal skinning, 64x64 tile binning, and 64-band shadow raster never pay the 220.1 ns C0<->C1 fabric hop.",
					Children: []flameNode{
						{ID: "4k_p13_geom_0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 869, Note: "5-core C1 X925 (16 MiB L3) 64x64 tile binning with zero cross-cluster atomic contention.",
							Children: []flameNode{
								{ID: "4k_p13_geom_0_l0", Name: "p2_flush_tiles_lp", Category: "geom", Samples: 190, Note: "Machine-code label `p2_flush_tiles_lp` inside P2 64x64 Tile Binning (0.09% of total 20-core samples; 21.9% of kernel)."},
								{ID: "4k_p13_geom_0_l1", Name: "p2_flush_tiles_nx", Category: "geom", Samples: 186, Note: "Machine-code label `p2_flush_tiles_nx` inside P2 64x64 Tile Binning (0.09% of total 20-core samples; 21.4% of kernel)."},
								{ID: "4k_p13_geom_0_l2", Name: "p2_sh_vtx", Category: "geom", Samples: 76, Note: "Machine-code label `p2_sh_vtx` inside P2 64x64 Tile Binning (0.04% of total 20-core samples; 8.7% of kernel)."},
								{ID: "4k_p13_geom_0_other", Name: "other (28 labels)", Category: "geom", Samples: 417, Note: "Remaining 28 smaller labels inside P2 64x64 Tile Binning."},
							},
						},
						{ID: "4k_p13_geom_1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 324, Note: "5-core C1 X925 (16 MiB L3) vertex transform, fused 4-wide NEON skeletal skinning, and 3D near-plane clipping.",
							Children: []flameNode{
								{ID: "4k_p13_geom_1_l0", Name: "p1_fps_vtx", Category: "geom", Samples: 77, Note: "Machine-code label `p1_fps_vtx` inside P1 Vertex + Skin + Clip (0.04% of total 20-core samples; 23.8% of kernel)."},
								{ID: "4k_p13_geom_1_l1", Name: "skf_norm", Category: "geom", Samples: 49, Note: "Machine-code label `skf_norm` inside P1 Vertex + Skin + Clip (0.02% of total 20-core samples; 15.1% of kernel)."},
								{ID: "4k_p13_geom_1_l2", Name: "p1_fvm_prj", Category: "geom", Samples: 34, Note: "Machine-code label `p1_fvm_prj` inside P1 Vertex + Skin + Clip (0.02% of total 20-core samples; 10.5% of kernel)."},
								{ID: "4k_p13_geom_1_other", Name: "other (21 labels)", Category: "geom", Samples: 164, Note: "Remaining 21 smaller labels inside P1 Vertex + Skin + Clip."},
							},
						},
						{ID: "4k_p13_geom_2", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 258, Note: "5-core C1 X925 (16 MiB L3) 64-band shadow depth rasterization.",
							Children: []flameNode{
								{ID: "4k_p13_geom_2_l0", Name: "p3_cb_lp", Category: "geom", Samples: 142, Note: "Machine-code label `p3_cb_lp` inside P3 64-Band Shadow Map (0.07% of total 20-core samples; 55.0% of kernel)."},
								{ID: "4k_p13_geom_2_l1", Name: "p3_tri", Category: "geom", Samples: 73, Note: "Machine-code label `p3_tri` inside P3 64-Band Shadow Map (0.04% of total 20-core samples; 28.3% of kernel)."},
								{ID: "4k_p13_geom_2_l2", Name: "p3_rx", Category: "geom", Samples: 42, Note: "Machine-code label `p3_rx` inside P3 64-Band Shadow Map (0.02% of total 20-core samples; 16.3% of kernel)."},
								{ID: "4k_p13_geom_2_other", Name: "other (1 labels)", Category: "geom", Samples: 1, Note: "Remaining 1 smaller labels inside P3 64-Band Shadow Map."},
							},
						},
						{ID: "4k_p13_geom_3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 10, Note: "Per-frame setup, Jolt NEON rigid-body physics, 24-register Lua JIT, and HUD overlay (<0.01% of total silicon time).",
							Children: []flameNode{
								{ID: "4k_p13_geom_3_l0", Name: "run_phase_work", Category: "geom", Samples: 3, Note: "Machine-code label `run_phase_work` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 30.0% of kernel)."},
								{ID: "4k_p13_geom_3_l1", Name: "eh_ret", Category: "geom", Samples: 2, Note: "Machine-code label `eh_ret` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 20.0% of kernel)."},
								{ID: "4k_p13_geom_3_l2", Name: "rf_sm_cp4m", Category: "geom", Samples: 2, Note: "Machine-code label `rf_sm_cp4m` inside P0 Setup / Physics / HUD (0.00% of total 20-core samples; 20.0% of kernel)."},
								{ID: "4k_p13_geom_3_other", Name: "other (3 labels)", Category: "geom", Samples: 3, Note: "Remaining 3 smaller labels inside P0 Setup / Physics / HUD."},
							},
						},
					},
				},
			},
		},
		ByCluster: flameNode{
			ID: "root", Name: "N1X 20-Core Silicon by DSU Cluster (4K UHD Ultra · 57 FPS · 17.52 ms)", Category: "root", Samples: 203080,
			Note: "Cluster-sharded breakdown exposing our 4-Mode Heterogeneous DSU Scheduler across C1 X925 (16M L3), C0 X925 (8M L3), C1 A725 (16M L3), and C0 A725 (8M L3).",
			Children: []flameNode{
				{ID: "4k_c1_x925", Name: "Cluster 1 · 5× Cortex-X925 (16 MiB L3)", Category: "cluster1", Samples: 50770, Note: "Primary 5-core Cortex-X925 cluster (16 MiB L3): handles 100% of 5-core P1–P3 geometry/binning/shadow, 10-core Post-FX at 720p, and all-20-core P4 TBDR shading & 4K Post-FX.",
					Children: []flameNode{
						{ID: "4k_c1_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 27966, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Shading (TBDR): 55.1% of cluster time (13.77% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 14906, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 29.4% of this cluster's time (7.34% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 5855, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 8W FP16 ACES + Pack: 11.5% of this cluster's time (2.88% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 2634, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.2% of this cluster's time (1.30% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 2281, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 4.5% of this cluster's time (1.12% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1838, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.6% of this cluster's time (0.91% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 352, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.7% of this cluster's time (0.17% of 20-core total)."},
								{ID: "4k_c1_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 100, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.05% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 14022, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P5–P10 · Post-FX: 27.6% of cluster time (6.90% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5526, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P7 Grade + CAS + Grain: 10.9% of this cluster's time (2.72% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3576, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 7.0% of this cluster's time (1.76% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 2227, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P9 Tiled GTAO: 4.4% of this cluster's time (1.10% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1961, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P10 Kawase Bloom: 3.9% of this cluster's time (0.97% of 20-core total)."},
								{ID: "4k_c1_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 732, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.4% of this cluster's time (0.36% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 4004, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> Sync / Barrier & Idle: 7.9% of cluster time (1.97% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 2437, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 4.8% of this cluster's time (1.20% of 20-core total)."},
								{ID: "4k_c1_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1567, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running Win32 Futex / Syscall: 3.1% of this cluster's time (0.77% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3335, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P4 · Raster (V-Buffer): 6.6% of cluster time (1.64% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3335, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 6.6% of this cluster's time (1.64% of 20-core total)."},
							},
						},
						{ID: "4k_c1_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 1443, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) -> P1–P3 · Geom & Shadow: 2.8% of cluster time (0.71% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_x925_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 856, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P2 64x64 Tile Binning: 1.7% of this cluster's time (0.42% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 322, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P1 Vertex + Skin + Clip: 0.6% of this cluster's time (0.16% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k2", Name: "P3 64-Band Shadow Map", Category: "geom", Samples: 258, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P3 64-Band Shadow Map: 0.5% of this cluster's time (0.13% of 20-core total)."},
								{ID: "4k_c1_x925_p13_geom_k3", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 7, Note: "Cluster 1 · 5× Cortex-X925 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c0_x925", Name: "Cluster 0 · 5× Cortex-X925 (8 MiB L3)", Category: "cluster2", Samples: 50770, Note: "Secondary 5-core Cortex-X925 cluster (8 MiB L3): joins P4 TBDR shading and 10-core Post-FX, skipping C1-local P1–P3 to avoid 220.1 ns cross-cluster L3 bounces.",
					Children: []flameNode{
						{ID: "4k_c0_x925_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 27745, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Shading (TBDR): 54.6% of cluster time (13.66% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 14907, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 29.4% of this cluster's time (7.34% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k1", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 5594, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 8W FP16 ACES + Pack: 11.0% of this cluster's time (2.75% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k2", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 2567, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 5.1% of this cluster's time (1.26% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k3", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 2290, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 4.5% of this cluster's time (1.13% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k4", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1891, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.7% of this cluster's time (0.93% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 410, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.8% of this cluster's time (0.20% of 20-core total)."},
								{ID: "4k_c0_x925_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 86, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running 2.5D Tile Z-Cull: 0.2% of this cluster's time (0.04% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 13626, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P5–P10 · Post-FX: 26.8% of cluster time (6.71% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5519, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P7 Grade + CAS + Grain: 10.9% of this cluster's time (2.72% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3206, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 6.3% of this cluster's time (1.58% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 2550, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P9 Tiled GTAO: 5.0% of this cluster's time (1.26% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1536, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P10 Kawase Bloom: 3.0% of this cluster's time (0.76% of 20-core total)."},
								{ID: "4k_c0_x925_p5_post_k4", Name: "P6 Motion Blur + Fused Bloom0", Category: "postfx", Samples: 815, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P6 Motion Blur + Fused Bloom0: 1.6% of this cluster's time (0.40% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 6176, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> Sync / Barrier & Idle: 12.2% of cluster time (3.04% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 3620, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 7.1% of this cluster's time (1.78% of 20-core total)."},
								{ID: "4k_c0_x925_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 2556, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running Win32 Futex / Syscall: 5.0% of this cluster's time (1.26% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3218, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P4 · Raster (V-Buffer): 6.3% of cluster time (1.58% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3218, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 6.3% of this cluster's time (1.58% of 20-core total)."},
							},
						},
						{ID: "4k_c0_x925_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 5, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_x925_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 4, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_x925_p13_geom_k1", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-X925 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c1_a725", Name: "Cluster 1 · 5× Cortex-A725 (16 MiB L3)", Category: "cluster0", Samples: 50770, Note: "Efficiency 5-core Cortex-A725 cluster sharing C1's 16 MiB L3: joins heavy P4 TBDR shading (and 4K Post-FX), yields small <=128-tile passes to X925, and bows out on the last 8 items via Anti-A725-Tail Guard.",
					Children: []flameNode{
						{ID: "4k_c1_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 26640, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Shading (TBDR): 52.5% of cluster time (13.12% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 13558, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 26.7% of this cluster's time (6.68% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 4872, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Tiled Lights (Dual-Light 6W): 9.6% of this cluster's time (2.40% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k2", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 4217, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 8W FP16 ACES + Pack: 8.3% of this cluster's time (2.08% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k3", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1850, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.6% of this cluster's time (0.91% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k4", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1682, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.3% of this cluster's time (0.83% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 321, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.6% of this cluster's time (0.16% of 20-core total)."},
								{ID: "4k_c1_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 140, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running 2.5D Tile Z-Cull: 0.3% of this cluster's time (0.07% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 10839, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P5–P10 · Post-FX: 21.3% of cluster time (5.34% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5437, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P7 Grade + CAS + Grain: 10.7% of this cluster's time (2.68% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3228, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 6.4% of this cluster's time (1.59% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 2173, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P9 Tiled GTAO: 4.3% of this cluster's time (1.07% of 20-core total)."},
								{ID: "4k_c1_a725_p5_post_k3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 9759, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> Sync / Barrier & Idle: 19.2% of cluster time (4.81% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 7815, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Ticket Barrier & DSU Dispatch: 15.4% of this cluster's time (3.85% of 20-core total)."},
								{ID: "4k_c1_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1944, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running Win32 Futex / Syscall: 3.8% of this cluster's time (0.96% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3527, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P4 · Raster (V-Buffer): 6.9% of cluster time (1.74% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3527, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 6.9% of this cluster's time (1.74% of 20-core total)."},
							},
						},
						{ID: "4k_c1_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 5, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c1_a725_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 4, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c1_a725_p13_geom_k1", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 1 · 5× Cortex-A725 (16 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
				{ID: "4k_c0_a725", Name: "Cluster 0 · 5× Cortex-A725 (8 MiB L3)", Category: "cluster0", Samples: 50770, Note: "Efficiency 5-core Cortex-A725 cluster sharing C0's 8 MiB L3: joins all-20-core P4 TBDR shading & 4K Post-FX with 4-tile (128 B) cache-isolated interleave eliminating OFF_GTAO_HALF false sharing.",
					Children: []flameNode{
						{ID: "4k_c0_a725_p4_shade", Name: "P4 · Shading (TBDR)", Category: "shading", Samples: 27267, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Shading (TBDR): 53.7% of cluster time (13.43% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p4_shade_k0", Name: "4-Wide SoA PBR + SVE2 Gather", Category: "shading", Samples: 13899, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 4-Wide SoA PBR + SVE2 Gather: 27.4% of this cluster's time (6.84% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k1", Name: "Tiled Lights (Dual-Light 6W)", Category: "shading", Samples: 4717, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Tiled Lights (Dual-Light 6W): 9.3% of this cluster's time (2.32% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k2", Name: "8W FP16 ACES + Pack", Category: "shading", Samples: 4393, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 8W FP16 ACES + Pack: 8.7% of this cluster's time (2.16% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k3", Name: "Shadows (Same-Texel + 4x4 PCF)", Category: "shading", Samples: 1951, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Shadows (Same-Texel + 4x4 PCF): 3.8% of this cluster's time (0.96% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k4", Name: "IBL / Octant HDRI (SVE2 SoA)", Category: "shading", Samples: 1779, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running IBL / Octant HDRI (SVE2 SoA): 3.5% of this cluster's time (0.88% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k5", Name: "16-Slot L1d Tri-Cache + TBN", Category: "shading", Samples: 399, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 16-Slot L1d Tri-Cache + TBN: 0.8% of this cluster's time (0.20% of 20-core total)."},
								{ID: "4k_c0_a725_p4_shade_k6", Name: "2.5D Tile Z-Cull", Category: "shading", Samples: 129, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running 2.5D Tile Z-Cull: 0.3% of this cluster's time (0.06% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p5_post", Name: "P5–P10 · Post-FX", Category: "postfx", Samples: 11077, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P5–P10 · Post-FX: 21.8% of cluster time (5.45% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p5_post_k0", Name: "P7 Grade + CAS + Grain", Category: "postfx", Samples: 5442, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P7 Grade + CAS + Grain: 10.7% of this cluster's time (2.68% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k1", Name: "P5 TAA + Fused Bloom0 (DC ZVA)", Category: "postfx", Samples: 3106, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P5 TAA + Fused Bloom0 (DC ZVA): 6.1% of this cluster's time (1.53% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k2", Name: "P9 Tiled GTAO", Category: "postfx", Samples: 2526, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P9 Tiled GTAO: 5.0% of this cluster's time (1.24% of 20-core total)."},
								{ID: "4k_c0_a725_p5_post_k3", Name: "P10 Kawase Bloom", Category: "postfx", Samples: 3, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P10 Kawase Bloom: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_sync_bar", Name: "Sync / Barrier & Idle", Category: "sync", Samples: 8677, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> Sync / Barrier & Idle: 17.1% of cluster time (4.27% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_sync_bar_k0", Name: "Ticket Barrier & DSU Dispatch", Category: "sync", Samples: 7083, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Ticket Barrier & DSU Dispatch: 14.0% of this cluster's time (3.49% of 20-core total)."},
								{ID: "4k_c0_a725_sync_bar_k1", Name: "Win32 Futex / Syscall", Category: "sync", Samples: 1594, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running Win32 Futex / Syscall: 3.1% of this cluster's time (0.78% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p4_rast", Name: "P4 · Raster (V-Buffer)", Category: "raster", Samples: 3741, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P4 · Raster (V-Buffer): 7.4% of cluster time (1.84% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p4_rast_k0", Name: "V-Buffer 2x4 Paired-Q Raster", Category: "raster", Samples: 3741, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running V-Buffer 2x4 Paired-Q Raster: 7.4% of this cluster's time (1.84% of 20-core total)."},
							},
						},
						{ID: "4k_c0_a725_p13_geom", Name: "P1–P3 · Geom & Shadow", Category: "geom", Samples: 8, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) -> P1–P3 · Geom & Shadow: 0.0% of cluster time (0.00% of all 20 cores).",
							Children: []flameNode{
								{ID: "4k_c0_a725_p13_geom_k0", Name: "P2 64x64 Tile Binning", Category: "geom", Samples: 5, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P2 64x64 Tile Binning: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_a725_p13_geom_k1", Name: "P1 Vertex + Skin + Clip", Category: "geom", Samples: 2, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P1 Vertex + Skin + Clip: 0.0% of this cluster's time (0.00% of 20-core total)."},
								{ID: "4k_c0_a725_p13_geom_k2", Name: "P0 Setup / Physics / HUD", Category: "geom", Samples: 1, Note: "Cluster 0 · 5× Cortex-A725 (8 MiB L3) running P0 Setup / Physics / HUD: 0.0% of this cluster's time (0.00% of 20-core total)."},
							},
						},
					},
				},
			},
		},
		PerCPUData: []charts.Values{
			{Key: "shading", Name: kit.Lit("P4 · Shading (TBDR)"), Slot: 1, Values: []float64{2.82, 2.74, 2.74, 2.72, 2.75, 2.75, 2.73, 2.73, 2.72, 2.72, 2.62, 2.61, 2.62, 2.62, 2.64, 2.69, 2.68, 2.69, 2.69, 2.68}},
			{Key: "postfx", Name: kit.Lit("P5–P10 · Post-FX"), Slot: 2, Values: []float64{1.39, 1.34, 1.37, 1.39, 1.40, 1.35, 1.34, 1.34, 1.34, 1.34, 1.06, 1.07, 1.06, 1.07, 1.07, 1.10, 1.10, 1.09, 1.09, 1.07}},
			{Key: "raster", Name: kit.Lit("P4 · Raster (V-Buffer)"), Slot: 3, Values: []float64{0.34, 0.32, 0.32, 0.35, 0.31, 0.30, 0.32, 0.32, 0.33, 0.32, 0.34, 0.35, 0.35, 0.35, 0.34, 0.37, 0.37, 0.37, 0.37, 0.36}},
			{Key: "geom", Name: kit.Lit("P1–P3 · Geom & Shadow"), Slot: 4, Values: []float64{0.14, 0.13, 0.14, 0.15, 0.15, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}},
			{Key: "sync", Name: kit.Lit("Sync / Barrier & Idle"), Slot: 5, Values: []float64{0.31, 0.46, 0.42, 0.39, 0.39, 0.60, 0.60, 0.61, 0.61, 0.62, 0.98, 0.96, 0.97, 0.95, 0.94, 0.84, 0.85, 0.85, 0.86, 0.88}},
		},
	},
}

func n1xFlamegraphSection(ctx context.Context) h.Node {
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
			Common: kit.Common{ID: "n1x-flame-workload", Size: kit.SizeSm},
			Label:  kit.Lit("N1X Workload Resolution"),
			Value:  workloadSig,
			Options: []kit.Option{
				{Value: "720p", Label: kit.Lit("720p Ultra (319 FPS · 104.3k Samples)")},
				{Value: "4k", Label: kit.Lit("4K UHD Ultra (57 FPS · 203.1k Samples)")},
			},
			OnChange: func(v string) {
				workloadSig.Set(v)
				zoomSig.Set("root")
				selectedSig.Set("root")
			},
		}),
		kit.Segmented(ctx, kit.SegmentedOpts{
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

	flameSVG := h.Div(
		infographicBoxStyle.Sheet(),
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
				tooltip := fmt.Sprintf("%s\n%.2f%% of total 20-core time (%.1f%% of parent)\n%d / %d AArch64 PC samples (~%.2f ms/frame)\nClick to zoom",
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
		CategoryTitle: kit.Lit("Pinned Worker Thread & DSU Cluster (C1 16 MiB L3 vs C0 8 MiB L3 · X925 + A725)"),
		ValueTitle:    kit.Lit("Share of Total 20-Core PC Samples (%)"),
		FormatValue:   func(v float64) string { return fmt.Sprintf("%.2f%%", v) },
	})

	return h.Section(
		h.ID("n1x-flamegraph"),
		sectionPadStyle.Sheet(),
		widgets.Stack(ctx, widgets.StackOpts{
			Gap: widgets.GapLG,
			Items: []func(context.Context) h.Node{
				func(ctx context.Context) h.Node {
					return widgets.PageHeader(ctx, widgets.PageHeaderOpts{
						Eyebrow:      kit.Lit("01 · REAL 20-CORE N1X PC-SAMPLED FLAMEGRAPH & PER-CLUSTER COMPUTE"),
						Title:        kit.Lit("Live-Sampled NVIDIA RTX Spark N1X Silicon Flamegraph (307,400 PC Samples)"),
						Lead:         kit.Lit("Captured directly across all 20 pinned AArch64 worker threads on Windows 11 ARM64 (104,320 samples at 720p Ultra + 203,080 samples at 4K UHD Ultra) and symbolized against all 1,472 machine-code labels in neon3d_n1x.hex. Click any bar to zoom in, toggle 720p vs 4K UHD, or inspect the 4-cluster DSU view."),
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
						Title: kit.Lit("Three Empirical Proofs Revealed by the 20-Core N1X Flamegraph"),
						Text:  kit.Lit("(1) 4-Mode Heterogeneous DSU Dispatcher in Action: In the 720p per-core chart, C1 X925 (t0-t4) absorbs 100% of P1-P3 geometry inside its 16 MiB L3, C0 X925 (t5-t9) joins Post-FX, and the 10x A725 cores intentionally stay parked during <=128-tile Post-FX to avoid 220.1 ns C0<->C1 bounces — then ALL 20 cores ignite at 4K UHD! (2) 2.62x Sync Collapse at 4K: Sync/Idle drops from 36.86% at 720p down to 14.09% at 4K (85.91% active 20-core compute; C1 X925 reaches 92.1% active!). (3) Wave 4 Same-Texel PCF Victory: Shadow PCF is crushed down to just 3.13% at 720p and 3.71% at 4K (sample_shadow_pcf = 0.94% at 4K) while P4 Shading + SVE2 Gather dominate 53.9% of 4K silicon."),
					})
				},
			},
		}),
	)
}

